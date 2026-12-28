#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace nc::rdma {

// One active RoCE v2 IPv4 GID per HCA, in host byte order. The switchless
// cables use disjoint /24s. Neither device names nor enumeration order travel
// over the control socket.
struct Inventory {
    std::array<uint32_t, 16> ip{};
};

struct Ring {
    int rails = 0;
    int peer[4][2]{};      // [rank][direction], 0 follows the cycle, 1 reverses it
    int device[4][2][2]{}; // [rank][direction][logical rail] -> local inventory index
};

// A four-vertex simple graph with degree two everywhere is a single cycle.
// Anchor it at rank zero and take its smaller neighbor first so every proxy
// agrees on directions. On each edge pair HCAs by subnet, then endpoint IP
// within a shared subnet (two halves of the same physical port).
inline Ring find_ring(const Inventory* nodes) {
    std::vector<int> links[4][4];
    for (int a = 0; a < 4; ++a) {
        const auto& ip = nodes[a].ip;
        for (int b = 0; b < 4; ++b) {
            if (a == b) continue;
            auto& edge = links[a][b];
            for (size_t i = 0; i < ip.size(); ++i) {
                if (!ip[i]) continue;
                for (auto other : nodes[b].ip) {
                    if (other && (ip[i] >> 8) == (other >> 8)) {
                        if (other == ip[i]) return {};
                        edge.push_back(static_cast<int>(i));
                        break;
                    }
                }
            }
            std::sort(edge.begin(), edge.end(), [&](int i, int j) { return ip[i] < ip[j]; });
        }
        int degree = 0;
        for (const auto& edge : links[a]) degree += !edge.empty();
        if (degree != 2) return {};
    }

    Ring ring;
    ring.rails = 2;
    int prev = -1, a = 0;
    for (int step = 0; step < 4; ++step) {
        int b = 0;
        while (b == prev || links[a][b].empty()) ++b;
        ring.peer[a][0] = b;
        ring.peer[b][1] = a;
        const auto& left = links[a][b];
        const auto& right = links[b][a];
        if (left.size() != right.size() || left.size() > 2) return {};
        ring.rails = std::min(ring.rails, static_cast<int>(left.size()));
        for (size_t r = 0; r < left.size(); ++r) {
            ring.device[a][0][r] = left[r];
            ring.device[b][1][r] = right[r];
        }
        prev = a;
        a = b;
    }
    return ring;
}

} // namespace nc::rdma
