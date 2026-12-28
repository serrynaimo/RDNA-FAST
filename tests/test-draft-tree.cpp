// [TAG_DRAFT_TREE] The likeliest tree of a random candidate lattice, see common_speculative_lattice_tree(), and the way through it

#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main() {
    std::mt19937 gen(1);
    for (int n_test = 0; n_test < 2000; ++n_test) {
        const int   top_k   = 2 + gen() % 15;
        const int   n_depth = 1 + gen() % 15;
        const int   n_nodes = 1 + gen() % 31;
        const float spread  = 0.1f + (gen() % 100) * 0.1f;
        const size_t stride = top_k * (top_k + 1) + gen() % 7;

        std::vector<float> lattice(stride * n_depth);
        std::normal_distribution<float> dis(0.0f, spread);
        for (int d = 0; d < n_depth; ++d) {
            for (int k = 0; k < top_k; ++k) {
                lattice[d*stride + k] = (float) (1000*d + k);
            }
            for (int i = top_k; i < top_k*(top_k + 1); ++i) {
                lattice[d*stride + i] = dis(gen);
            }
        }

        llama_tokens tokens;
        std::vector<uint32_t> paths;
        common_speculative_lattice_tree(lattice.data(), stride, n_depth, top_k, n_nodes, 1.0f, 0.0f, tokens, paths);

        // as many rows as asked for, unless the lattice has fewer
        size_t n_all = 0;
        for (size_t d = 0, n = top_k; d < (size_t) n_depth && n_all < 31; ++d, n *= top_k) {
            n_all += n;
        }
        CHECK(tokens.size() == std::min<size_t>(n_nodes, n_all) && paths.size() == tokens.size());

        // a limit on the chance only ends the tree earlier
        llama_tokens tokens_min;
        std::vector<uint32_t> paths_min;
        common_speculative_lattice_tree(lattice.data(), stride, n_depth, top_k, n_nodes, 1.0f, 0.1f, tokens_min, paths_min);
        CHECK(tokens_min.size() <= tokens.size() && paths_min.size() == tokens_min.size());

        std::map<uint32_t, int> depth = { { 1, 0 } };           // path -> position after the last token
        std::map<uint32_t, int> cand  = { { 1, 0 } };           // path -> candidate at that position
        std::map<uint32_t, std::set<int>> children;
        for (size_t i = 0; i < tokens.size(); ++i) {
            const uint32_t own    = 1u << (i + 1);
            const uint32_t parent = paths[i] & ~own;
            CHECK((paths[i] & own) && (paths[i] & ~own) < own); // the row itself is the last one on its path
            CHECK(depth.count(parent));                          // parents come first
            const int d = (int) std::bitset<32>(paths[i]).count() - 1;
            CHECK(d == depth[parent] + 1);
            CHECK(i == 0 || d >= (int) std::bitset<32>(paths[i - 1]).count() - 1); // in the order of the positions
            const int k = tokens[i] - 1000*(d - 1);
            CHECK(k >= 0 && k < top_k);
            CHECK(children[parent].insert(k).second);            // no token twice after the same row
            depth[paths[i]] = d;
            cand [paths[i]] = k;
        }
        // every row goes on with exactly its own children, also if a token is the same as the one before it
        llama_tokens repeated;
        for (const uint32_t path : paths) {
            repeated.push_back(cand[path]);
        }
        for (int32_t row = 0; row <= (int32_t) paths.size(); ++row) {
            const uint32_t path = row == 0 ? 1 : paths[row - 1];
            for (int k = 0; k < top_k; ++k) {
                const int32_t next = common_draft_tree_next(repeated, paths, row, k);
                CHECK((next > row) == (children.count(path) && children[path].count(k)));
                CHECK(next == -1 || (next > row && cand[paths[next - 1]] == k && (paths[next - 1] & ~(1u << next)) == path));
            }
        }
        // no token is left out for a less likely one after the same row
        for (const auto & [parent, ks] : children) {
            const float * scores = lattice.data() + depth[parent]*stride + top_k + cand[parent]*top_k;
            float worst = INFINITY;
            for (const int k : ks) {
                worst = std::min(worst, scores[k]);
            }
            for (int k = 0; k < top_k; ++k) {
                CHECK(ks.count(k) || scores[k] <= worst);
            }
        }
    }
    printf("OK\n");
    return 0;
}
