#pragma once

// CAFE-3: online per-request controller for chain draft width (MTP, DFlash/DFlash2/DSpark).
//
// The controller only chooses a per-round CAP on the chain draft length (0 = target-only round). It never touches
// tokens, sampler state or the verify rule, so every emitted token is still produced by the unchanged target
// verification (greedy compare or rejection sampling) -- the emitted law is the static law. A static --draft-p-min
// keeps acting INSIDE the drafter as the floor: the cap bounds the width from above, p-min may stop earlier.
//
// Design (handoffs/active/speculative-decoding.md, CAFE-3; scripts/diagnostics/cafe3-adaptive/controller.h):
//   - per-position acceptance EMA s[i] = P(round commits draft position i | cap allowed position i). Rounds whose
//     cap did not reach i are censored for s[i]; a p-min early stop under a cap that allowed i counts as 0, so the
//     estimate is the marginal gain of allowing position i under the active p-min floor.
//   - per-cap round-time EMA c[w] (draft + verify + accept/rollback; measured draft-call to draft-call).
//   - score(w) = (1 + sum_{i<w} s[i]) / c[w]  (committed tokens per microsecond, higher = better).
//   - probe-before-veto: every eligible cap (incl. 0) is measured before a cost estimate can veto it.
//   - stale refresh: any cap not chosen for `gap` rounds is re-measured (oldest first).
//   - zero re-probe with exponential back-off (Cascade-style): when 0 wins, a positive cap is still re-probed after
//     1, 2, 4, ... gap rounds; a probe that beats 0 resets the back-off. Zero can never be absorbing.
//   - position-0 draft probability: not consumed directly; the static p-min already gates position 0 on it inside
//     the drafter, and s[0] measures the resulting position-0 commit rate.
//
// SPEC-WIDTH-468 / DETREND "SPIRIT" upgrades:
//   - prefix-length de-trending: online T_hat(L) = a + b*L (a > 0, b >= 0; slope pooled WITHIN each width so a
//     width's own cost cannot be read as drift). Round times are re-based to L_ref by
//     clip(T_hat(L_ref)/T_hat(L), 0.5, 2) before any EMA; L_ref is moved (and the stored estimates rescaled) before
//     the clip can bite on long growth.
//   - switch hysteresis: every width needs >= 3 samples before comparison; the incumbent (starts at --draft-max) is
//     replaced only after 5 consecutive confirming windows in which the challenger's de-trended reward exceeds it by
//     c = 2 standard errors. A pending challenger is the width run in those windows (fresh evidence).
//   - SPEC-CONF.1 hook: conf_width() cuts a draft where the cumulative draft probability drops below
//     LLAMA_CAFE3_CONF_MIN (default 0 = off). Cut positions are censored, not counted as rejections.
//
// Default OFF: enabled only by LLAMA_CAFE3_ADAPTIVE=1 (exact). Optional LLAMA_CAFE3_ALPHA (round-time EMA, default 0.2;
// the acceptance EMA uses alpha/4) and
// LLAMA_CAFE3_GAP (stale/back-off ceiling in rounds, default 64).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

struct common_cafe3_ctrl {
    int      max_w = 0;
    double   alpha = 0.2;  // round-time EMA
    double   alpha_acc = 0.05; // acceptance EMA (Bernoulli samples: a slower EMA, sd ~ sqrt(a/(2-a)) * 0.5)
    uint32_t gap   = 64;

    std::vector<double>   cost; // per cap, us/round
    std::vector<bool>     seen; // per cap
    std::vector<uint64_t> last; // per cap, round index of last observation
    std::vector<double>   acc;  // per position, commit probability given the cap allowed it

    uint64_t round     = 0;
    uint64_t next_zero = 0;
    uint32_t backoff   = 1;
    uint32_t cursor    = 0;
    bool     zero_probe = false;

    // stats
    uint64_t n_probe  = 0;
    uint64_t n_switch = 0;

    // hysteresis
    static constexpr uint32_t min_samples = 3;
    static constexpr uint32_t n_confirm   = 5;
    static constexpr double   conf_c      = 2.0;
    int      incumbent  = 0;
    int      challenger = -1;
    uint32_t streak     = 0;
    std::vector<uint32_t> n_obs;   // per cap
    std::vector<double>   r_mean;  // per cap, de-trended reward (committed tokens / us)
    std::vector<double>   r_var;
    std::vector<uint32_t> n_acc;   // per position

    // de-trending: exponentially forgotten regression moments per cap
    struct moments { double n = 0, mx = 0, my = 0, sxx = 0, sxy = 0; };
    std::vector<moments> mom;
    bool   detrend = true;
    double l_ref   = -1.0;

    common_cafe3_ctrl() = default;
    common_cafe3_ctrl(int max_width, double a = 0.2, uint32_t g = 64) { init(max_width, a, g); }

    void init(int max_width, double a = 0.2, uint32_t g = 64) {
        max_w = std::max(0, std::min(64, max_width));
        alpha = (std::isfinite(a) && a > 0.0 && a <= 1.0) ? a : 0.2;
        alpha_acc = alpha / 4.0;
        gap   = std::max<uint32_t>(g, (uint32_t) max_w + 1);
        cost.assign(max_w + 1, 0.0);
        seen.assign(max_w + 1, false);
        last.assign(max_w + 1, 0);
        acc.assign(max_w, 0.0);
        for (int i = 0; i < max_w; ++i) {
            acc[i] = std::pow(0.5, i + 1);
        }
        round = next_zero = 0;
        backoff = 1;
        cursor = 0;
        zero_probe = false;
        n_probe = 0;
        n_switch = 0;
        incumbent = max_w;
        challenger = -1;
        streak = 0;
        n_obs.assign(max_w + 1, 0);
        r_mean.assign(max_w + 1, 0.0);
        r_var.assign(max_w + 1, 0.0);
        n_acc.assign(max_w, 0);
        mom.assign(max_w + 1, moments());
        l_ref = -1.0;
    }

    double slope() const {
        double xx = 0.0, xy = 0.0;
        for (const auto & m : mom) { xx += m.sxx; xy += m.sxy; }
        return xx > 1e-9 ? std::max(0.0, xy / xx) : 0.0;
    }

    double intercept() const {
        const double b = slope();
        double n = 0.0, s = 0.0;
        for (const auto & m : mom) { n += m.n; s += m.n * (m.my - b * m.mx); }
        return n > 0.0 ? std::max(1e-6, s / n) : 1e-6;
    }

    double t_hat(double L) const { return intercept() + slope() * L; }

    static double clip_scale(double s) { return std::max(0.5, std::min(2.0, s)); }

    // returns round_us re-based to l_ref
    double rebase(int sel, double round_us, double L) {
        if (!detrend || L < 0.0) {
            return round_us;
        }
        moments & m = mom[sel];
        const double lambda = 0.98;
        m.n *= lambda; m.sxx *= lambda; m.sxy *= lambda;
        m.n += 1.0;
        const double dx = L - m.mx;
        const double dy = round_us - m.my;
        m.mx += dx / m.n;
        m.my += dy / m.n;
        m.sxx += dx * (L - m.mx);
        m.sxy += dx * (round_us - m.my);
        if (l_ref < 0.0) {
            l_ref = L;
        }
        double s = clip_scale(t_hat(l_ref) / t_hat(L));
        if (s < 0.8 || s > 1.25) {
            const double k = 1.0 / s; // T_hat(L) / T_hat(old l_ref)
            for (int w = 0; w <= max_w; ++w) {
                cost[w]   *= k;
                r_mean[w] /= k;
                r_var[w]  /= k * k;
            }
            l_ref = L;
            s = 1.0;
        }
        return round_us * s;
    }

    bool comparable(int limit) const {
        for (int w = 0; w <= limit; ++w) {
            if (n_obs[w] < min_samples) {
                return false;
            }
        }
        return true;
    }

    // score(w) - score(inc) beyond c standard errors (> 0: confirming)
    double margin(int w, int inc) const {
        const double n_max_eff = (2.0 - alpha) / alpha; // the score moves with the faster round-time EMA
        const double se2 = r_var[w]   / std::min((double) n_obs[w],   n_max_eff) +
                           r_var[inc] / std::min((double) n_obs[inc], n_max_eff);
        return score(w) - score(inc) - conf_c * std::sqrt(se2) - 1e-9 * score(inc);
    }

    void update_incumbent() {
        if (!comparable(max_w)) {
            return;
        }
        if (challenger >= 0) {
            if (margin(challenger, incumbent) > 0.0) {
                streak++;
            } else {
                challenger = -1;
                streak = 0;
            }
        } else {
            double best = 0.0;
            for (int w = 0; w <= max_w; ++w) {
                if (w != incumbent && margin(w, incumbent) > best) {
                    best = margin(w, incumbent);
                    challenger = w;
                }
            }
            streak = challenger >= 0 ? 1 : 0;
        }
        if (challenger >= 0 && streak >= n_confirm) {
            incumbent  = challenger;
            challenger = -1;
            streak     = 0;
            backoff    = 1;
            next_zero  = round + 1;
            n_switch++;
        }
    }

    // SPEC-CONF.1: leading positions whose cumulative probability stays >= conf_min (at least 1); conf_min <= 0: all
    static int conf_width(const std::vector<float> & p, double conf_min) {
        const int n = (int) p.size();
        if (!(conf_min > 0.0) || n == 0) {
            return n;
        }
        double cum = 1.0;
        int k = 0;
        for (; k < n; ++k) {
            cum *= std::isfinite(p[k]) ? std::max(0.0f, std::min(1.0f, p[k])) : 0.0f;
            if (cum < conf_min) {
                break;
            }
        }
        return std::max(1, k);
    }

    double tokens(int w) const {
        double t = 1.0;   // the target's correction/bonus token
        double prev = 1.0;
        for (int i = 0; i < w; ++i) {
            prev = std::min(prev, acc[i]); // prefix survival is non-increasing
            t += prev;
        }
        return t;
    }

    double score(int w) const {
        return cost[w] > 0.0 ? tokens(w) / cost[w] : 0.0;
    }

    // cap: the legal width this round (context limit / --draft-max). Returns the selected cap in [0, min(cap, max_w)].
    int select(int cap) {
        const int limit = std::max(0, std::min(cap, max_w));
        int  sel   = -1;
        zero_probe = false;
        // probe-before-veto: min_samples per cap, least sampled first
        for (int w = 0; w <= limit; ++w) {
            if (n_obs[w] < min_samples && (sel < 0 || n_obs[w] < n_obs[sel])) {
                sel = w;
            }
        }
        if (sel < 0 && challenger >= 0 && challenger <= limit) {
            sel = challenger; // confirmation window
        }
        if (sel < 0) {
            for (int w = 0; w <= limit; ++w) {
                if (round - last[w] >= gap && (sel < 0 || last[w] < last[sel])) {
                    sel = w;
                }
            }
        }
        if (sel >= 0) {
            n_probe += sel != std::min(incumbent, limit);
            return sel;
        }
        sel = std::min(incumbent, limit);
        if (sel == 0 && limit > 0 && round >= next_zero) {
            sel        = 1 + (int) (cursor++ % (uint32_t) limit);
            zero_probe = true;
            n_probe++;
        }
        return sel;
    }

    // sel: cap chosen by select(); n_drafted: tokens actually drafted (<= sel); n_accepted: draft tokens committed;
    // round_us: wall time of the whole round; L: prefix length of the round (< 0: unknown, no de-trending);
    // n_allowed: positions not censored by a confidence cut (< 0: all of sel)
    void observe(int sel, int n_drafted, int n_accepted, double round_us, double L = -1.0, int n_allowed = -1) {
        if (sel < 0 || sel > max_w || !std::isfinite(round_us) || round_us <= 0.0) {
            zero_probe = false;
            return;
        }
        n_drafted  = std::max(0, std::min(n_drafted, sel));
        n_accepted = std::max(0, std::min(n_accepted, n_drafted));
        const double t = rebase(sel, round_us, L);
        cost[sel] = seen[sel] ? cost[sel] + alpha * (t - cost[sel]) : t;
        seen[sel] = true;
        last[sel] = ++round;
        const int n_upd = n_allowed < 0 ? sel : std::min(sel, n_allowed);
        for (int i = 0; i < n_upd; ++i) {
            const double a = std::max(alpha_acc, 1.0 / (++n_acc[i] + 1));
            acc[i] += a * ((i < n_accepted ? 1.0 : 0.0) - acc[i]);
        }
        const double r = (1.0 + n_accepted) / t;
        const double a = std::max(alpha_acc, 1.0 / ++n_obs[sel]);
        const double d = r - r_mean[sel];
        r_mean[sel] += a * d;
        r_var[sel]   = (1.0 - a) * (r_var[sel] + a * d * d);
        if (zero_probe) {
            backoff   = (score(sel) > score(0) || r > score(0)) ? 1u : std::min(gap, backoff * 2u);
            next_zero = round + backoff;
        }
        zero_probe = false;
        update_incumbent();
    }

    static double env_conf_min() {
        const char * v = std::getenv("LLAMA_CAFE3_CONF_MIN");
        const double c = v ? std::atof(v) : 0.0;
        return (c > 0.0 && c <= 1.0) ? c : 0.0;
    }
    static bool env_enabled() {
        const char * v = std::getenv("LLAMA_CAFE3_ADAPTIVE");
        return v && std::string(v) == "1";
    }
    static double env_alpha() {
        const char * v = std::getenv("LLAMA_CAFE3_ALPHA");
        return v ? std::atof(v) : 0.2;
    }
    static uint32_t env_gap() {
        const char * v = std::getenv("LLAMA_CAFE3_GAP");
        const long g = v ? std::atol(v) : 64;
        return g > 0 ? (uint32_t) g : 64u;
    }
};
