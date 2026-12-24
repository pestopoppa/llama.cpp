#pragma once

#include <cstdint>

struct ggml_cuda_graph_capture {
    enum class action { eager, capture, replay };

    bool warmed = false;
    bool ready = false;
    uint64_t replays = 0;

    action decide(bool changed, bool invalidated, bool has_instance, bool direct) {
        const bool valid = ready && has_instance && !invalidated;
        if (valid && !changed) {
            return action::replay;
        }

        const bool capture = valid ? direct && replays >= 3 :
                warmed && !ready && !changed && !invalidated;
        warmed = true;
        ready = capture;
        replays = 0;
        return capture ? action::capture : action::eager;
    }

    void launched(bool captured) {
        if (!captured) {
            ++replays;
        }
    }
};
