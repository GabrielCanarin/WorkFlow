// Whole lines out of links between two places each, as they meet.
#pragma once
#include <cstdint>
#include <utility>
#include <vector>

namespace {

struct Chains {
    // The places of the lines one after the other, and where each ends: below zero for a closed
    // one, which ends where it begins.
    std::vector<int64_t> places, ends;
};

class LinkChains {
  public:
    LinkChains(const std::vector<int64_t>& links, int64_t placeCount) : pairs_(links.size()) {
        std::vector<int64_t> name(placeCount, -1);
        for (size_t i = 0; i < links.size(); i++) {
            int64_t& known = name[links[i]];
            if (known < 0) {
                known = int64_t(places_.size());
                places_.push_back(links[i]);
            }
            pairs_[i] = known;
        }
        first_.assign(places_.size() + 1, 0);
        for (const int64_t node : pairs_) first_[node + 1]++;
        for (size_t i = 0; i < places_.size(); i++) first_[i + 1] += first_[i];
        beside_.resize(links.size());
        used_.assign(links.size(), 0);
        std::vector<int64_t> next(first_.begin(), first_.end() - 1);
        for (size_t i = 0; i < links.size(); i += 2) {
            beside_[next[pairs_[i]]++] = pairs_[i + 1];
            beside_[next[pairs_[i + 1]]++] = pairs_[i];
        }
    }

    // From ends and forks first, so that only rings are left to start in the middle.
    Chains chained() {
        for (const bool middle : {false, true})
            for (int64_t start = 0; start < int64_t(places_.size()); start++)
                if ((degree(start) == 2) == middle) follow(start);
        return std::move(found_);
    }

  private:
    std::vector<int64_t> pairs_, places_, first_, beside_;
    std::vector<char> used_;
    Chains found_;

    int64_t degree(int64_t node) const { return first_[node + 1] - first_[node]; }

    void follow(int64_t start) {
        for (int64_t i = first_[start]; i < first_[start + 1]; i++) {
            if (used_[i]) continue;
            add(start);
            int64_t before = start, here = beside_[i];
            for (;;) {
                use(before, here);
                use(here, before);
                add(here);
                if (degree(here) != 2 || here == start) break;
                const int64_t one = beside_[first_[here]], other = beside_[first_[here] + 1];
                before = std::exchange(here, one == before ? other : one);
                if (isUsed(before, here)) break;
            }
            const int64_t end = int64_t(found_.places.size());
            found_.ends.push_back(found_.places.back() == places_[start] ? -end : end);
        }
    }

    void add(int64_t node) { found_.places.push_back(places_[node]); }

    void use(int64_t from, int64_t to) {
        for (int64_t i = first_[from]; i < first_[from + 1]; i++)
            if (beside_[i] == to) used_[i] = 1;
    }

    bool isUsed(int64_t from, int64_t to) const {
        for (int64_t i = first_[from]; i < first_[from + 1]; i++)
            if (beside_[i] == to) return used_[i];
        return false;
    }
};

}  // namespace
