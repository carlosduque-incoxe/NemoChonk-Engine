#include "nc_rdma_topology.h"

#include <cassert>
#include <cstdio>

using nc::rdma::Inventory;
using nc::rdma::find_ring;

int main() {
    // All labeled four-cycles, opposite enumeration order at the two ends.
    int order[] = {0, 1, 2, 3};
    do {
        for (int rails : {1, 2}) {
            for (bool shared : {true, false}) {
                Inventory nodes[4]{};
                for (int i = 0; i < 4; ++i) {
                    for (int r = 0; r < rails; ++r) {
                        uint32_t subnet = (1 + 2 * i + (shared ? 0 : r)) << 8;
                        nodes[order[i]].ip[r] = subnet + 1 + r;
                        nodes[order[(i + 1) % 4]].ip[3 - r] = subnet + 3 + r;
                    }
                }
                auto ring = find_ring(nodes);
                assert(ring.rails == rails);
                assert(ring.peer[0][0] == std::min(order[1], order[3]));
                for (int i = 0; i < 4; ++i) {
                    int a = order[i], b = order[(i + 1) % 4];
                    int d = ring.peer[a][0] == b ? 0 : 1;
                    assert(ring.peer[a][d] == b && ring.peer[b][1 - d] == a);
                    for (int r = 0; r < rails; ++r) {
                        assert(ring.device[a][d][r] == r);
                        assert(ring.device[b][1 - d][r] == 3 - r);
                    }
                }
                nodes[0].ip[0] = 0;
                if (rails == 1 || shared) assert(!find_ring(nodes).rails);
                else assert(find_ring(nodes).rails == 1);
            }
        }
    } while (std::next_permutation(order + 1, order + 4));

    Inventory nodes[4]{};
    assert(!find_ring(nodes).rails);
    for (int i = 0; i < 4; ++i) nodes[i].ip[0] = 256 + i;
    assert(!find_ring(nodes).rails); // switched
    std::puts("RDMA topology OK");
}
