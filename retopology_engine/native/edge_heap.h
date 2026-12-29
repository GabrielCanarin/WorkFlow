// Edges by their cost, the cheapest on top. Equal costs come out in the order Blender's BLI_heap
// gives them, which depends on every step they took through it.
#pragma once
#include <cfloat>
#include <vector>

namespace {

class EdgeHeap {
  public:
    explicit EdgeHeap(int edges) : places_(edges, -1) { heap_.reserve(edges); }

    bool empty() const { return heap_.empty(); }
    float least() const { return heap_[0].cost; }

    // Whether the edge has a cost that lets it collapse.
    bool knows(int edge) const {
        const int at = places_[edge];
        return at >= 0 && heap_[at].cost != FLT_MAX;
    }

    void set(int edge, float cost) {
        const int at = places_[edge];
        if (at < 0) {
            heap_.push_back({cost, edge});
            places_[edge] = int(heap_.size()) - 1;
            rise(places_[edge]);
        } else if (cost < heap_[at].cost) {
            heap_[at].cost = cost;
            rise(at);
        } else if (cost > heap_[at].cost) {
            heap_[at].cost = cost;
            sink(at);
        }
    }

    int pop() {
        const int edge = heap_[0].edge;
        places_[edge] = -1;
        const Entry last = heap_.back();
        heap_.pop_back();
        if (!heap_.empty()) {
            put(0, last);
            sink(0);
        }
        return edge;
    }

    // Up to the top whatever it costs, and out from there.
    void remove(int edge) {
        int at = places_[edge];
        if (at < 0) return;
        const Entry removed = heap_[at];
        for (; at > 0; at = above(at)) put(at, heap_[above(at)]);
        heap_[0] = removed;
        pop();
    }

  private:
    struct Entry {
        float cost;
        int edge;
    };
    std::vector<Entry> heap_;
    std::vector<int> places_;

    static int above(int at) { return (at - 1) >> 1; }

    void put(int at, Entry entry) {
        heap_[at] = entry;
        places_[entry.edge] = at;
    }

    void rise(int at) {
        const Entry moved = heap_[at];
        for (; at > 0 && !(heap_[above(at)].cost < moved.cost); at = above(at))
            put(at, heap_[above(at)]);
        put(at, moved);
    }

    void sink(int at) {
        const Entry moved = heap_[at];
        const int size = int(heap_.size());
        for (;;) {
            // Three levels down, which will be read soon.
            if (const int far = 8 * at + 7; far < size) __builtin_prefetch(&heap_[far]);
            const int left = 2 * at + 1, right = left + 1;
            int least = at;
            float cost = moved.cost;
            if (left < size && heap_[left].cost < cost) {
                least = left;
                cost = heap_[left].cost;
            }
            if (right < size && heap_[right].cost < cost) least = right;
            if (least == at) break;
            put(at, heap_[least]);
            at = least;
        }
        put(at, moved);
    }
};

}  // namespace
