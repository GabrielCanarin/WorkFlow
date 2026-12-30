// A number for each pair of vertices, for small meshes that are looked at one after the other: it
// is emptied at once and keeps its room.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

class SideTable {
  public:
    // Empty, with room for so many pairs.
    void open(size_t pairs) {
        size_t size = 64;
        while (size < 2 * pairs) size *= 2;
        if (slots_.size() < size) {
            slots_.assign(size, Slot());
            turn_ = 0;
        }
        if (!++turn_) {
            slots_.assign(slots_.size(), Slot());
            turn_ = 1;
        }
    }
    // Zero at first.
    int& at(int one, int other) {
        Slot& slot = slots_[find(key(one, other))];
        if (slot.turn != turn_) slot = {key(one, other), 0, turn_};
        return slot.value;
    }
    int get(int one, int other, int otherwise) const {
        const Slot& slot = slots_[find(key(one, other))];
        return slot.turn == turn_ ? slot.value : otherwise;
    }

  private:
    struct Slot {
        std::uint64_t key = 0;
        int value = 0;
        std::uint32_t turn = 0;
    };

    static std::uint64_t key(int one, int other) {
        return ((std::uint64_t)(std::uint32_t)one << 32) | (std::uint32_t)other;
    }
    size_t find(std::uint64_t key) const {
        constexpr std::uint64_t kGolden = 11400714819323198485ull;
        const size_t last = slots_.size() - 1;
        size_t i = ((key * kGolden) >> 40) & last;
        while (slots_[i].turn == turn_ && slots_[i].key != key) i = (i + 1) & last;
        return i;
    }

    std::vector<Slot> slots_;
    std::uint32_t turn_ = 0;
};

}  // namespace
