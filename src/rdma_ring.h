#pragma once

#include "nc_rdma.h"
#include "nc_rdma_topology.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <infiniband/verbs.h>

namespace nc::rdma {

constexpr uint32_t CHUNK = 128 * 1024;
constexpr int MAX_CHUNKS = (RDMA_SLOT_CAP + CHUNK - 1) / CHUNK;
constexpr int SQ_DEPTH = 512;

// Appended to the registered HOST_NUMA slab only on a ring. Indexed by slot
// and direction of travel (the same index at origin, relay and destination).
struct RelayStorage {
    struct alignas(64) Inbox {
        uint64_t info;               // raw op and sender's actual byte count
        uint64_t ready[MAX_CHUNKS]; // separate aligned release write per chunk
    };
    Inbox inbox[RDMA_SLOTS][2];
    uint64_t credit[RDMA_SLOTS][2];
    // RS has a distinct shard for the opposite rank. Root-only traffic
    // must also stay out of an intermediate GPU's input and wait flags.
    alignas(64) uint8_t staging[RDMA_SLOTS][2][RDMA_SLOT_CAP];
};

// One RC QP and CQ per physical HCA. Reuse descriptors after ibv_post_send.
// Every batch ends in one signaled WR, so each CQE retires an exact SQ prefix.
class RingQueue {
    static constexpr int MAX_WR = 2 * MAX_CHUNKS + 4; // info, chunks, markers, direct data/flag
    static_assert(MAX_WR < SQ_DEPTH);
    ibv_qp* qp_ = nullptr;
    ibv_cq* cq_ = nullptr;
    uint64_t remote_ = 0;
    uintptr_t base_ = 0;
    ibv_send_wr wr_[MAX_WR]{};
    ibv_sge sg_[MAX_WR]{};
    uint64_t values_[MAX_WR]{};
    int used_ = 0;
    int pending_ = 0;

    void append(const void* src, uint32_t bytes, const void* dst, bool inline_data) {
        auto& wr = wr_[used_];
        auto& sg = sg_[used_];
        sg.addr = reinterpret_cast<uintptr_t>(src);
        sg.length = bytes;
        wr.wr.rdma.remote_addr = remote_ + (reinterpret_cast<uintptr_t>(dst) - base_);
        wr.send_flags = inline_data ? IBV_SEND_INLINE : 0;
        if (used_) wr_[used_ - 1].next = &wr;
        ++used_;
    }

public:
    void init(ibv_qp* qp, ibv_cq* cq, void* base, uint64_t remote, uint32_t lkey, uint32_t rkey) {
        qp_ = qp;
        cq_ = cq;
        base_ = reinterpret_cast<uintptr_t>(base);
        remote_ = remote;
        for (int i = 0; i < MAX_WR; ++i) {
            sg_[i].lkey = lkey;
            wr_[i].opcode = IBV_WR_RDMA_WRITE;
            wr_[i].sg_list = &sg_[i];
            wr_[i].num_sge = 1;
            wr_[i].wr.rdma.rkey = rkey;
        }
    }

    bool space() const { return pending_ <= SQ_DEPTH - MAX_WR; }
    bool busy() const { return pending_ != 0; }

    void word(uint64_t value, uint64_t* dst) {
        values_[used_] = value;
        append(&values_[used_], sizeof(value), dst, true);
    }

    void data(const uint8_t* src, uint32_t bytes, uint8_t* dst) {
        if (bytes) append(src, bytes, dst, false);
    }

    void submit(unsigned tag) {
        auto& tail = wr_[used_ - 1];
        tail.next = nullptr;
        tail.send_flags |= IBV_SEND_SIGNALED;
        tail.wr_id = (uint64_t(used_) << 32) | tag;
        ibv_send_wr* bad = nullptr;
        int e = ibv_post_send(qp_, wr_, &bad);
        if (e) {
            std::fprintf(stderr, "[rdma] ring QP %u post failed: %s\n", qp_->qp_num, std::strerror(e));
            std::abort();
        }
        pending_ += used_;
        used_ = 0;
    }

    template<class Complete>
    void poll(Complete complete) {
        if (!pending_) return;
        ibv_wc wc[16];
        int n = ibv_poll_cq(cq_, 16, wc);
        if (n < 0) {
            std::fprintf(stderr, "[rdma] ring QP %u CQ poll failed\n", qp_->qp_num);
            std::abort();
        }
        for (int i = 0; i < n; ++i) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                std::fprintf(stderr, "[rdma] ring QP %u completion failed: %s\n",
                             qp_->qp_num, ibv_wc_status_str(wc[i].status));
                std::abort();
            }
            pending_ -= static_cast<int>(wc[i].wr_id >> 32);
            complete(static_cast<unsigned>(wc[i].wr_id));
        }
    }
};

class RingProxy {
    // Completion tags. The two RS banks cannot be rearmed while outstanding.
    static constexpr unsigned TX = 1, FORWARD = TX + 2;
    struct Bank {
        uint64_t seq = 0;
        int pending = 0;
    } bank_[2];

    struct Relay {
        uint64_t seen = 0;
        uint32_t chunk = 0;
        bool return_credit = false;
    } relay_[RDMA_SLOTS][2];
    uint64_t awaiting_[RDMA_SLOTS][2]{};
    uint64_t next_ = 1;
    const RdmaDevChannel& ch_;
    RelayStorage& mem_;
    const int* peer_;
    int opposite_;

    struct Slice {
        uint32_t start;
        uint32_t size;
    };

    bool dual(uint32_t bytes, uint32_t raw) const {
        return !(raw & RDMA_FLAG_FORCE_1RAIL) && ch_.num_rails == 2 && bytes >= ch_.dual_rail_bytes;
    }

    Slice slice(uint32_t bytes, uint32_t raw, int rail) const {
        uint32_t mid = dual(bytes, raw) ? (bytes / 2) & ~63u : bytes;
        return rail == 0 ? Slice{0, mid} : Slice{mid, bytes - mid};
    }

    static bool root_only(uint32_t op) {
        return op == RDMA_OP_GATHER_ROOT || op == RDMA_OP_BCAST_ACK;
    }

    // The neighbor already needs this same payload for AR/AG and broadcast.
    // Forward it directly out of its receive slot, including a flag-only ACK.
    uint8_t* relay_buffer(int slot, int d, int src, uint32_t op) {
        return op == RDMA_OP_RS || root_only(op) ? mem_.staging[slot][d] : ch_.src[slot][src];
    }

    bool credited(int slot) {
        for (int d = 0; d < 2; ++d) {
            if (awaiting_[slot][d] &&
                __atomic_load_n(&mem_.credit[slot][d], __ATOMIC_ACQUIRE) != awaiting_[slot][d]) return false;
        }
        return true;
    }

    void first_hop(RingQueue& q, int slot, int d, Slice part, uint32_t bytes, uint32_t raw) {
        const uint32_t op = raw & RDMA_OP_MASK;
        const auto* src = op == RDMA_OP_RS ? ch_.rs_tx[next_ & 1][opposite_] : ch_.src[slot][ch_.rank];
        auto* dst = relay_buffer(slot, d, ch_.rank, op);
        auto& box = mem_.inbox[slot][d];
        q.word((uint64_t(raw) << 32) | bytes, &box.info);
        // Even a zero-byte ACK must be forwarded and credited.
        uint32_t off = 0;
        do {
            const uint32_t n = std::min(CHUNK, part.size - off);
            const uint32_t pos = part.start + off;
            q.data(src + pos, n, dst + pos);
            q.word(next_, &box.ready[off / CHUNK]);
            off += n;
        } while (off < part.size);
        awaiting_[slot][d] = next_;
    }

    // Additional bytes needed for this neighbor after the first hop.
    Slice direct_slice(int d, int rail, uint32_t bytes, uint32_t raw) const {
        const uint32_t op = raw & RDMA_OP_MASK;
        if (op == RDMA_OP_ALLREDUCE && dual(bytes, raw) && bytes > 2 * CHUNK) {
            // Each edge carries one direct copy plus half a relayed copy.
            // Split the direct-only half so both QPs carry ~3/4 of a payload.
            const auto rest = slice(bytes, raw, 1 - d);
            uint32_t cut = (rest.size / 2) & ~63u;
            return rail == d ? Slice{rest.start, cut} : Slice{rest.start + cut, rest.size - cut};
        }
        if (rail == d && op != RDMA_OP_RS && !root_only(op)) return {};
        return slice(bytes, raw, rail);
    }

    void originate() {
        const int slot = next_ % RDMA_SLOTS;
        const auto* post = ch_.post[slot];
        uint64_t seen = __atomic_load_n(&post->seq, __ATOMIC_ACQUIRE);
        if (seen < next_ || !credited(slot)) return;
        if (seen > next_) {
            std::fprintf(stderr, "[rdma] rank %d missed ring post %llu (saw %llu)\n", ch_.rank,
                         static_cast<unsigned long long>(next_), static_cast<unsigned long long>(seen));
            std::abort();
        }
        const uint32_t bytes = __atomic_load_n(&post->nbytes, __ATOMIC_RELAXED);
        const uint32_t raw = __atomic_load_n(&post->op, __ATOMIC_RELAXED);
        const uint32_t op = raw & RDMA_OP_MASK;
        const int bank = next_ & 1;
        const bool from_root = op == RDMA_OP_BCAST || op == RDMA_OP_GATHER_ACK;
        const bool ack = op == RDMA_OP_GATHER_ACK || op == RDMA_OP_BCAST_ACK;
        if (bytes > ch_.cap || op > RDMA_OP_RS || (ack && bytes) ||
            (from_root && ch_.rank != 0) || (root_only(op) && ch_.rank == 0)) {
            std::fprintf(stderr, "[rdma] invalid ring post: op=%u bytes=%u\n", raw, bytes);
            std::abort();
        }
        if (op == RDMA_OP_RS && bank_[bank].pending) return;
        const bool signal = op == RDMA_OP_RS && (raw & RDMA_FLAG_SIGNAL_TX);
        const int rails = dual(bytes, raw) ? 2 : 1;
        for (int d = 0; d < 2; ++d) {
            for (int r = 0; r < rails; ++r) if (!queue[d][r].space()) return;
        }

        // Send the forwarding stripes first. Logical rail 0 goes clockwise,
        // rail 1 counterclockwise. For RS the direct shard follows the far
        // shard on the same SQ, and one trailing CQE covers both DMA reads.
        for (int side = 0; side < 2; ++side) {
            for (int r = 0; r < rails; ++r) {
                const auto part = slice(bytes, raw, r);
                const int d = r ^ side;
                const bool direct = !root_only(op) || peer_[d] == 0;
                const bool via = d == r && (!root_only(op) || opposite_ == 0);
                if (!direct && !via) continue;
                auto& q = queue[d][r];
                if (via) first_hop(q, slot, d, part, bytes, raw);
                if (direct) {
                    const auto extra = direct_slice(d, r, bytes, raw);
                    auto* local = ch_.src[slot][ch_.rank];
                    const auto* src = op == RDMA_OP_RS ? ch_.rs_tx[bank][peer_[d]] : local;
                    q.data(src + extra.start, extra.size, local + extra.start);
                    q.word(next_, &ch_.wait[slot][ch_.rank][r]->seq);
                }
                if (signal) {
                    bank_[bank].seq = next_;
                    ++bank_[bank].pending;
                }
                q.submit(signal ? TX + bank : 0);
            }
        }
        ++next_;
    }

    // No dependency on this rank's post. In particular a broadcast worker
    // may still be waiting on its own input before it can even post an ACK.
    void forward(int slot, int d) {
        auto& state = relay_[slot][d];
        if (state.return_credit) {
            auto& back = queue[1 - d][d];
            if (!back.space()) return;
            back.word(state.seen, &mem_.credit[slot][d]);
            back.submit(0);
            state.return_credit = false;
        }
        auto& box = mem_.inbox[slot][d];
        uint64_t seq = __atomic_load_n(&box.ready[state.chunk], __ATOMIC_ACQUIRE);
        if (seq <= state.seen) return;
        // The aligned marker follows info and this chunk on a strictly
        // ordered MR. Pair the DMA read with the provider's doorbell barrier.
#if defined(__aarch64__)
        asm volatile("dmb oshld" ::: "memory");
#endif
        const uint64_t info = __atomic_load_n(&box.info, __ATOMIC_RELAXED);
        const uint32_t raw = info >> 32;
        const auto part = slice(static_cast<uint32_t>(info), raw, d);
        // Use the complementary physical rail for hop two, preserving the
        // logical flag index. FORCE_1RAIL uses rail zero end to end.
        const int rail = ch_.num_rails == 2 && !(raw & RDMA_FLAG_FORCE_1RAIL) ? 1 - d : 0;
        auto& q = queue[d][rail];
        if (!q.space()) return;
        const int src = peer_[1 - d];
        const uint32_t start = state.chunk * CHUNK;
        const uint32_t pos = part.start + start;
        const uint32_t n = std::min(CHUNK, part.size - start);
        q.data(relay_buffer(slot, d, src, raw & RDMA_OP_MASK) + pos, n, ch_.src[slot][src] + pos);
        if (start + n == part.size) {
            q.word(seq, &ch_.wait[slot][src][d]->seq);
            q.submit(FORWARD + 2 * slot + d);
            state.seen = seq;
            state.chunk = 0;
        } else {
            q.submit(0);
            ++state.chunk;
        }
    }

    void complete(unsigned tag) {
        if (tag >= FORWARD) {
            const unsigned id = tag - FORWARD;
            relay_[id / 2][id % 2].return_credit = true;
        } else if (tag >= TX) {
            const int b = tag - TX;
            if (--bank_[b].pending == 0) {
                __atomic_store_n(ch_.rs_tx_done[b], bank_[b].seq, __ATOMIC_RELEASE);
            }
        }
    }

public:
    RingQueue queue[2][2];

    RingProxy(const RdmaDevChannel& ch, RelayStorage& storage, const Ring& ring)
        : ch_(ch), mem_(storage), peer_(ring.peer[ch.rank]),
          opposite_(ring.peer[peer_[0]][0]) {}

    void progress() {
        for (int d = 0; d < 2; ++d) {
            for (int r = 0; r < ch_.num_rails; ++r) {
                queue[d][r].poll([this](unsigned tag) { complete(tag); });
            }
        }
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            for (int d = 0; d < ch_.num_rails; ++d) forward(s, d);
        }
        originate();
    }

    // Called only after all ranks have synchronized their GPUs. No new
    // payload is possible, but final CQEs and credit writes can still trail.
    bool drained() {
        for (auto& side : queue) for (auto& q : side) if (q.busy()) return false;
        for (int s = 0; s < RDMA_SLOTS; ++s) {
            if (!credited(s)) return false;
            for (auto& state : relay_[s]) if (state.return_credit) return false;
        }
        return true;
    }
};

} // namespace nc::rdma
