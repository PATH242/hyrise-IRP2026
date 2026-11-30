#include "sort.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <format>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <numeric>
#include <ranges>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <boost/sort/pdqsort/pdqsort.hpp>

#include "uninitialized_vector.hpp"

#include "all_type_variant.hpp"
#include "hyrise.hpp"
#include "operators/abstract_operator.hpp"
#include "operators/abstract_read_only_operator.hpp"
#include "operators/operator_performance_data.hpp"
#include "resolve_type.hpp"
#include "scheduler/abstract_task.hpp"
#include "scheduler/job_task.hpp"
#include "scheduler/node_queue_scheduler.hpp"
#include "scheduler/operator_task.hpp"
#include "storage/abstract_segment.hpp"
#include "storage/base_segment_accessor.hpp"
#include "storage/chunk.hpp"
#include "storage/pos_lists/row_id_pos_list.hpp"
#include "storage/reference_segment.hpp"
#include "storage/segment_accessor.hpp"
#include "storage/segment_iterate.hpp"
#include "storage/table.hpp"
#include "storage/value_segment.hpp"
#include "types.hpp"
#include "utils/assert.hpp"
#include "utils/timer.hpp"

namespace {

using namespace hyrise;

// The number of bytes after that long strings are shortened.
constexpr size_t STRING_CUTOFF = 64;

// Divide left by right and round up to the next larger integer.
auto div_ceil(const auto left, const auto right) {
  DebugAssert(right > 0, "Divisor must be larger than 0.");
  return (left + right - 1) / right;
}

// Run generation (sink phase): the materialized row array is split into one contiguous slice per active worker, each
// slice is sorted independently into one sorted run (DuckDB: one thread-local sorted run per thread), and the runs are
// k-way merged afterwards. The algorithm is a compile-time switch so that all variants share one code path for
// everything else (materialization, merge path, merge, output).
//   Pdqsort   - boost::sort::pdqsort with the full comparator. Unstable.
//   Radix     - the out-of-place LSD/MSD radix sort below. Stable.
//   Vergesort - run detection and run merging on top of VERGESORT_FALLBACK (DuckDB v1.4 design). Unstable: upstream
//               vergesort reverses non-ascending stretches, including stretches of equal keys.
enum class RunGenerationAlgorithm : uint8_t { Pdqsort, Radix, Vergesort };
constexpr auto RUN_GENERATION = RunGenerationAlgorithm::Vergesort;

// Sorts the parts of a run that vergesort does not cover with detected runs.
//   SkaSort - in-place MSD radix sort over the 8-byte inline prefix; pdqsort for small partitions and, if the key is
//             longer than 8 bytes, for prefix ties (DuckDB v1.4 cascade: vergesort -> ska sort -> pdqsort). Unstable.
//   Radix   - the out-of-place radix sort below (not part of the DuckDB design; kept for ablation).
enum class VergesortFallback : uint8_t { SkaSort, Radix };
constexpr auto VERGESORT_FALLBACK = VergesortFallback::SkaSort;

// Vergesort and ska sort tuning constants, all set to the upstream defaults.
// Below VERGESORT_MIN_SIZE rows, vergesort does not probe for runs (upstream: 128).
constexpr size_t VERGESORT_MIN_SIZE = 128;
// Ska sort: partitions below this size go to StdSortFallback, i.e., vergesort + pdqsort_branchless (StdSortThreshold).
constexpr size_t SKA_SORT_STD_SORT_THRESHOLD = 128;
// Ska sort: partitions below this size use American flag sort, larger ones ska byte sort (AmericanFlagSortThreshold).
constexpr size_t SKA_SORT_AMERICAN_FLAG_THRESHOLD = 1024;

// Merge of the sorted runs (sorted_run_merger.cpp in DuckDB v1.4.0). Both variants share the k-way merge path
// boundaries; they differ in how a partition is merged.
//   LoserTree       - k-way merge with a loser (tournament) tree, as described in the DuckDB v1.4 blog post.
//   ConcatVergesort - what DuckDB v1.4.0 actually does (SortedRunMergerLocalState::TemplatedMergePartition): copy the
//                     partition's slice of every run into one buffer and sort it with vergesort + pdqsort_branchless.
//                     Vergesort detects the slices as runs and merges them pairwise with std::inplace_merge.
enum class MergeAlgorithm : uint8_t { LoserTree, ConcatVergesort };
constexpr auto MERGE_ALGORITHM = MergeAlgorithm::ConcatVergesort;

// How the merged output is cut into partitions (one task each).
//   PerWorker - one partition per active worker, of equal size.
//   FixedSize - DuckDB v1.4.0 (Sort::Finalize): partitions of MERGE_PARTITION_SIZE rows (DEFAULT_ROW_GROUP_SIZE), or
//               MERGE_PARTITION_SIZE_SINGLE_THREADED rows (STANDARD_VECTOR_SIZE) with a single thread. The last
//               partition takes the remainder. Partitions are picked up by workers as they become free.
enum class MergePartitioning : uint8_t { PerWorker, FixedSize };
constexpr auto MERGE_PARTITIONING = MergePartitioning::PerWorker;
constexpr size_t MERGE_PARTITION_SIZE = 122'880;
constexpr size_t MERGE_PARTITION_SIZE_SINGLE_THREADED = 2'048;

// Radix sort tuning constants.
constexpr size_t RADIX_BUCKET_SIZE = 256;
constexpr size_t RADIX_INSERTION_SORT_THRESHOLD = 24;

// Given an unsorted_table and a pos_list that defines the output order, this materializes all columns in the table,
// creating chunks of output_chunk_size rows at maximum.
std::shared_ptr<Table> write_materialized_output_table(const std::shared_ptr<const Table>& unsorted_table,
                                                       RowIDPosList pos_list, const ChunkOffset output_chunk_size) {
  // First, we create a new table as the output
  // We have decided against duplicating MVCC data in https://github.com/hyrise/hyrise/issues/408
  auto output = std::make_shared<Table>(unsorted_table->column_definitions(), TableType::Data, output_chunk_size);

  // After we created the output table and initialized the column structure, we can start adding values. Because the
  // values are not sorted by input chunks anymore, we can't process them chunk by chunk. Instead the values are copied
  // column by column for each output row.

  const auto output_chunk_count = div_ceil(pos_list.size(), output_chunk_size);
  Assert(pos_list.size() == unsorted_table->row_count(), "Mismatching size of input table and PosList.");

  // Materialize column by column, starting a new ValueSegment whenever output_chunk_size is reached
  const auto input_chunk_count = unsorted_table->chunk_count();
  const auto output_column_count = unsorted_table->column_count();
  const auto row_count = unsorted_table->row_count();

  // Vector of segments for each chunk
  auto output_segments_by_chunk = std::vector(output_chunk_count, Segments(output_column_count));

  auto materialize_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  materialize_tasks.reserve(output_column_count * output_chunk_count);
  for (auto column_id = ColumnID{0}; column_id < output_column_count; ++column_id) {
    const auto column_data_type = output->column_data_type(column_id);
    const auto column_is_nullable = unsorted_table->column_is_nullable(column_id);

    resolve_data_type(column_data_type, [&](auto type) {
      using ColumnDataType = typename decltype(type)::type;

      auto accessor_by_chunk_id =
          std::make_shared<std::vector<std::unique_ptr<AbstractSegmentAccessor<ColumnDataType>>>>(input_chunk_count);
      for (auto input_chunk_id = ChunkID{0}; input_chunk_id < input_chunk_count; ++input_chunk_id) {
        const auto chunk = unsorted_table->get_chunk(input_chunk_id);
        Assert(chunk, "Physically deleted chunk should not reach this point, see get_chunk #1686.");
        const auto abstract_segment = chunk->get_segment(column_id);
        DebugAssert(abstract_segment, "Segment should exist.");
        (*accessor_by_chunk_id)[input_chunk_id] = create_segment_accessor<ColumnDataType>(abstract_segment);
        DebugAssert((*accessor_by_chunk_id)[input_chunk_id], "Accessor must be initialized.");
      }

      for (auto output_chunk_id = ChunkID{0}; output_chunk_id < output_chunk_count; ++output_chunk_id) {
        materialize_tasks.emplace_back(std::make_shared<JobTask>([&, column_id, output_chunk_id, output_chunk_size,
                                                                  row_count, column_is_nullable,
                                                                  accessor_by_chunk_id]() {
          const auto output_segment_begin = output_chunk_id * output_chunk_size;
          const auto output_segment_end =
              std::min(output_segment_begin + output_chunk_size, static_cast<uint32_t>(row_count));
          const auto output_segment_size = output_segment_end - output_segment_begin;

          auto value_segment_values = pmr_vector<ColumnDataType>();
          value_segment_values.reserve(output_segment_size);
          auto value_segment_null_values = pmr_vector<bool>();
          if (column_is_nullable) {
            value_segment_null_values.reserve(output_segment_size);
          }

          const auto pos_list_begin = pos_list.begin() + output_segment_begin;
          const auto pos_list_end = pos_list.begin() + output_segment_end;
          for (const auto [input_chunk_id, input_chunk_offset] : std::ranges::subrange(pos_list_begin, pos_list_end)) {
            DebugAssert((*accessor_by_chunk_id)[input_chunk_id], "ChunkID must be valid.");
            auto value = (*accessor_by_chunk_id)[input_chunk_id]->access(input_chunk_offset);
            value_segment_null_values.push_back(!value);
            value_segment_values.push_back((value) ? *value : ColumnDataType{});
          }

          if (column_is_nullable) {
            const auto value_segment = std::make_shared<ValueSegment<ColumnDataType>>(
                std::move(value_segment_values), std::move(value_segment_null_values));
            output_segments_by_chunk[output_chunk_id][column_id] = value_segment;
          } else {
            const auto value_segment = std::make_shared<ValueSegment<ColumnDataType>>(std::move(value_segment_values));
            output_segments_by_chunk[output_chunk_id][column_id] = value_segment;
          }
        }));
      }
    });
  }

  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(materialize_tasks);

  for (auto& segments : output_segments_by_chunk) {
    output->append_chunk(segments);
  }

  return output;
}

// Given an unsorted_table and an input_pos_list that defines the output order, this writes the output table as a
// reference table. This is usually faster, but can only be done if a single column in the input table does not
// reference multiple tables. An example where this restriction applies is the sorted result of a union between two
// tables. The restriction is needed because a ReferenceSegment can only reference a single table. It does, however,
// not necessarily apply to joined tables, so two tables referenced in different columns is fine.
//
// If unsorted_table is of TableType::Data, this is trivial and the input_pos_list is used to create the output
// reference table. If the input is already a reference table, the double indirection needs to be resolved.
std::shared_ptr<Table> write_reference_output_table(const std::shared_ptr<const Table>& unsorted_table,
                                                    RowIDPosList input_pos_list, const ChunkOffset output_chunk_size) {
  // First we create a new table as the output
  // We have decided against duplicating MVCC data in https://github.com/hyrise/hyrise/issues/408
  auto output_table = std::make_shared<Table>(unsorted_table->column_definitions(), TableType::References);

  const auto resolve_indirection = unsorted_table->type() == TableType::References;
  const auto column_count = output_table->column_count();

  const auto output_chunk_count = div_ceil(input_pos_list.size(), output_chunk_size);
  Assert(input_pos_list.size() == unsorted_table->row_count(), "Mismatching size of input table and PosList.");

  // Vector of segments for each chunk
  auto output_segments_by_chunk = std::vector<Segments>(output_chunk_count, Segments(column_count));

  if (!resolve_indirection && input_pos_list.size() <= output_chunk_size) {
    // Shortcut: No need to copy RowIDs if input_pos_list is small enough and we do not need to resolve the indirection.
    const auto output_pos_list = std::make_shared<RowIDPosList>(std::move(input_pos_list));
    auto& output_segments = output_segments_by_chunk.at(0);
    for (auto column_id = ColumnID{0}; column_id < column_count; ++column_id) {
      output_segments[column_id] = std::make_shared<ReferenceSegment>(unsorted_table, column_id, output_pos_list);
    }
  } else {
    // Collect all segments from the input table.
    const auto input_chunk_count = unsorted_table->chunk_count();
    auto input_segments = std::vector(column_count, std::vector<std::shared_ptr<AbstractSegment>>(input_chunk_count));
    for (auto chunk_id = ChunkID{0}; chunk_id < input_chunk_count; ++chunk_id) {
      const auto chunk = unsorted_table->get_chunk(chunk_id);
      for (auto column_id = ColumnID{0}; column_id < column_count; ++column_id) {
        input_segments[column_id][chunk_id] = chunk->get_segment(column_id);
        DebugAssert(input_segments[column_id][chunk_id], "Expected valid segment.");
      }
    }
    // To keep the implementation simple, we write the output ReferenceSegments in column and chunk pairs. This means
    // that even if input ReferenceSegments share a PosList, the output will contain independent PosLists. While this
    // is slightly more expensive to generate and slightly less efficient for following operators, we assume that the
    // lion's share of the work has been done before the Sort operator is executed and that the relative cost of this
    // is acceptable. In the future, this could be improved.

    auto output_write_column_tasks = std::vector<std::shared_ptr<AbstractTask>>();
    output_write_column_tasks.reserve(column_count * output_chunk_count);
    for (auto column_id = ColumnID{0}; column_id < column_count; ++column_id) {
      for (auto output_chunk_id = ChunkID{0}; output_chunk_id < output_chunk_count; ++output_chunk_id) {
        output_write_column_tasks.emplace_back(std::make_shared<JobTask>([&, column_id, output_chunk_id]() {
          auto input_pos_list_offset = static_cast<size_t>(output_chunk_id) * output_chunk_size;
          auto input_pos_list_end = std::min(input_pos_list_offset + output_chunk_size, input_pos_list.size());

          const auto first_reference_segment =
              std::dynamic_pointer_cast<ReferenceSegment>(input_segments[column_id][output_chunk_id]);
          const auto referenced_table =
              resolve_indirection ? first_reference_segment->referenced_table() : unsorted_table;
          const auto referenced_column_id = resolve_indirection ? first_reference_segment->referenced_column_id()
                                                                : ColumnID{static_cast<uint16_t>(column_id)};

          auto output_pos_list = std::make_shared<RowIDPosList>();
          output_pos_list->reserve(output_chunk_size);

          // Iterate over rows in sorted input pos list, dereference them if necessary, and write a chunk every
          // `output_chunk_size` rows.
          for (; input_pos_list_offset < input_pos_list_end; ++input_pos_list_offset) {
            const auto& row_id = input_pos_list[input_pos_list_offset];
            if (resolve_indirection) {
              const auto& input_reference_segment =
                  static_cast<ReferenceSegment&>(*input_segments[column_id][row_id.chunk_id]);
              DebugAssert(input_reference_segment.referenced_table() == referenced_table,
                          "Input column references more than one table.");
              DebugAssert(input_reference_segment.referenced_column_id() == referenced_column_id,
                          "Input column references more than one column.");
              const auto& input_reference_pos_list = input_reference_segment.pos_list();
              output_pos_list->emplace_back((*input_reference_pos_list)[row_id.chunk_offset]);
            } else {
              output_pos_list->emplace_back(row_id);
            }
          }

          output_segments_by_chunk[output_chunk_id][column_id] =
              std::make_shared<ReferenceSegment>(referenced_table, referenced_column_id, output_pos_list);
        }));
      }
    }

    Hyrise::get().scheduler()->schedule_and_wait_for_tasks(output_write_column_tasks);
  }

  for (auto& segments : output_segments_by_chunk) {
    output_table->append_chunk(segments);
  }

  return output_table;
}

// BEGIN_SORT_KERNELS (marker for standalone kernel tests)

/**
 * Implementation of DuckDB's static memcmp. This optimizes calls to memcmp by passing a compile-time known length. If
 * optimized correctly the compiler would resolve the implementation to a switch like statement.
 *
 * `start` and `end` define the range of compile-time known lengthes.
 */
template <size_t start, size_t end>
int static_memcmp(std::byte* left, std::byte* right, size_t len) {
  if (len == start) {
    return memcmp(left, right, start);
  }
  if constexpr (start < end) {
    return static_memcmp<start + 1, end>(left, right, len);
  } else {
    return memcmp(left, right, len);
  }
}

// Load the first min(8, key_size) key bytes into a uint64 with byte 0 in the most-significant position (and zero
// padding for short keys), so that a plain unsigned compare of two prefixes equals memcmp of those bytes.
inline uint64_t load_key_prefix(const std::byte* key, size_t key_size) {
  uint64_t prefix = 0;
  const size_t byte_count = std::min<size_t>(8, key_size);
  // key 0 is the MSD
  for (size_t index = 0; index < byte_count; ++index) {
    // Byte shift
    prefix |= static_cast<uint64_t>(std::to_integer<uint8_t>(key[index])) << (56 - 8 * index);
  }
  return prefix;
}

struct NormalizedKeyRow {
  constexpr NormalizedKeyRow(std::byte* key_head, RowID row_id) noexcept : key_head(key_head), row_id(row_id) {}

  // First 8 key bytes, resolved from the cache-resident row array;
  uint64_t prefix = 0;
  std::byte* key_head = nullptr;
  RowID row_id;

  bool less_than(const NormalizedKeyRow& other, size_t expected_size) const {
    if (expected_size == 0) {
      return false;
    }
    if (prefix != other.prefix) {
      return prefix < other.prefix;
    }
    // Prefix tie: If the key is no longer than the prefix, they are equal. Don't change order.
    if (expected_size <= sizeof(uint64_t)) {
      return false;
    }
    DebugAssert(key_head, "NormalizedKey is not valid.");
    DebugAssert(other.key_head, "NormalizedKey is not valid.");
    return static_memcmp<1, 32>(key_head + sizeof(uint64_t), other.key_head + sizeof(uint64_t),
                                expected_size - sizeof(uint64_t)) < 0;
  }
};

// ---------------------------------------------------------------------------------------------------------------------
// Radix sort (run generation or vergesort fallback; not part of the DuckDB v1.4 design, kept for ablation). LSD for
// keys <= 4 bytes, MSD otherwise, with an insertion-sort base case and a single-bucket skip. Operates only on the
// first `key_size` (= normalized_key_size) bytes, never the padded tail, so the uninitialized padding is never read.
// Stable (counting-sort scatter in input order + strict-less insertion sort).
// ---------------------------------------------------------------------------------------------------------------------

[[maybe_unused]] inline size_t radix_byte_at(const NormalizedKeyRow& row, size_t byte_index) {
  return static_cast<size_t>(std::to_integer<uint8_t>(row.key_head[byte_index]));
}

[[maybe_unused]] inline void insertion_sort_run(NormalizedKeyRow* begin, NormalizedKeyRow* end, size_t key_size) {
  for (auto* i = begin + 1; i < end; ++i) {
    const auto value = *i;
    auto* j = i;
    while (j > begin && value.less_than(*(j - 1), key_size)) {
      *j = *(j - 1);
      --j;
    }
    *j = value;
  }
}

[[maybe_unused]] void msd_radix_sort(NormalizedKeyRow* begin, NormalizedKeyRow* end, NormalizedKeyRow* res,
                                     size_t byte_index, size_t key_size) {
  const auto row_count = static_cast<size_t>(end - begin);
  if (row_count <= 1) {
    return;
  }
  if (row_count <= RADIX_INSERTION_SORT_THRESHOLD || byte_index >= key_size) {
    insertion_sort_run(begin, end, key_size);
    return;
  }

  auto count = std::array<size_t, RADIX_BUCKET_SIZE>{};
  for (auto* it = begin; it != end; ++it) {
    ++count[radix_byte_at(*it, byte_index)];
  }

  // Single-bucket skip: if every row shares this byte, recurse without moving any data.
  if (count[radix_byte_at(*begin, byte_index)] == row_count) {
    msd_radix_sort(begin, end, res, byte_index + 1, key_size);
    return;
  }

  auto bucket_start = std::array<size_t, RADIX_BUCKET_SIZE>{};
  // Prefix sum to get each bucket start index in the output array.
  auto running = size_t{0};
  for (auto bucket = size_t{0}; bucket < RADIX_BUCKET_SIZE; ++bucket) {
    bucket_start[bucket] = running;
    running += count[bucket];
  }

  auto cursor = bucket_start;  // copy: scatter cursors
  for (auto* it = begin; it != end; ++it) {
    res[cursor[radix_byte_at(*it, byte_index)]++] = *it;
  }
  std::copy(res, res + row_count, begin);

  for (auto bucket = size_t{0}; bucket < RADIX_BUCKET_SIZE; ++bucket) {
    if (count[bucket] > 1) {
      msd_radix_sort(begin + bucket_start[bucket], begin + bucket_start[bucket] + count[bucket],
                     res + bucket_start[bucket], byte_index + 1, key_size);
    }
  }
}

[[maybe_unused]] void lsd_radix_sort(NormalizedKeyRow* begin, NormalizedKeyRow* end, NormalizedKeyRow* res,
                                     size_t key_size) {
  const auto row_count = static_cast<size_t>(end - begin);
  if (row_count <= 1) {
    return;
  }
  auto* src = begin;
  auto* dst = res;
  for (auto pass = size_t{0}; pass < key_size; ++pass) {
    const auto byte_index = key_size - 1 - pass;  // least-significant byte first
    auto count = std::array<size_t, RADIX_BUCKET_SIZE>{};
    for (auto i = size_t{0}; i < row_count; ++i) {
      ++count[radix_byte_at(src[i], byte_index)];
    }
    auto bucket_start = std::array<size_t, RADIX_BUCKET_SIZE>{};
    auto running = size_t{0};
    for (auto bucket = size_t{0}; bucket < RADIX_BUCKET_SIZE; ++bucket) {
      bucket_start[bucket] = running;
      running += count[bucket];
    }
    for (auto i = size_t{0}; i < row_count; ++i) {
      dst[bucket_start[radix_byte_at(src[i], byte_index)]++] = src[i];
    }
    std::swap(src, dst);
  }
  if (src != begin) {  // odd number of passes: land the result back in `begin`
    std::copy(src, src + row_count, begin);
  }
}

// `res` must be at least (end - begin) long.
[[maybe_unused]] void radix_sort(NormalizedKeyRow* begin, NormalizedKeyRow* end, NormalizedKeyRow* res,
                                 size_t key_size) {
  if (end - begin <= 1) {
    return;
  }
  if (key_size <= 4) {
    lsd_radix_sort(begin, end, res, key_size);
  } else {
    msd_radix_sort(begin, end, res, 0, key_size);
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Ska sort (vergesort fallback). Port of DuckDB v1.4.0's vendored third_party/ska_sort/ska_sort.hpp
// (inplace_radix_sort<128, 1024> with DuckDB's SkaExtractKey from src/common/sorting/sorted_run.cpp), with the 8-byte
// inline prefix as the extracted key (DuckDB: SORT_KEY::part0). Per partition:
//   size <= 1                               -> done
//   size <  SKA_SORT_STD_SORT_THRESHOLD     -> StdSortFallback              (DuckDB: vergesort + pdqsort_branchless)
//   size <  SKA_SORT_AMERICAN_FLAG_THRESHOLD -> American flag sort
//   otherwise                               -> ska byte sort (unrolled four times)
// The radix depth is ska_sort_width = min(8, key_size) bytes (DuckDB: min(sort width, 8)). After the last byte, keys
// of at most 8 bytes are fully ordered and recursion stops; longer keys (DuckDB: requires_next_sort) hand each
// partition to StdSortFallback with the full comparator. The radix passes read only row.prefix, which lives in the
// row array, so they never dereference key_head.
//
// Not ported: ByteIsSkippable (DuckDB skips the NULL byte of leading non-NULL fixed-width columns; Hyrise does not
// emit a NULL byte for non-nullable columns, so there is nothing to skip) and the Interrupted() check.
// ---------------------------------------------------------------------------------------------------------------------

inline size_t prefix_byte_at(const NormalizedKeyRow& row, const size_t byte_index) {
  return static_cast<size_t>((row.prefix >> (56 - (8 * byte_index))) & uint64_t{0xFF});
}

struct SkaPartitionInfo {
  size_t count = 0;
  size_t offset = 0;
  size_t next_offset = 0;
};

// Upstream custom_std_partition: like std::partition, but guarantees that `predicate` is called exactly once per
// element, in order (the predicate of the ska byte sort has side effects).
template <typename Predicate>
uint8_t* ska_custom_partition(uint8_t* begin, uint8_t* end, const Predicate& predicate) {
  for (;; ++begin) {
    if (begin == end) {
      return end;
    }
    if (!predicate(*begin)) {
      break;
    }
  }
  auto* it = begin;
  for (++it; it != end; ++it) {
    if (!predicate(*it)) {
      continue;
    }
    std::swap(*begin, *it);
    ++begin;
  }
  return begin;
}

void ska_sort_partition(NormalizedKeyRow* begin, NormalizedKeyRow* end, size_t byte_index, size_t key_size);

template <typename Fallback>
void vergesort(NormalizedKeyRow* first, NormalizedKeyRow* last, size_t key_size, const Fallback& fallback);

// DuckDB StdSortFallback: vergesort with pdqsort_branchless as its fallback, using the full comparator ("LNK note
// that we use the full comparison (not just extracted key) here"). Used for small partitions and for prefix ties.
void ska_std_sort_fallback(NormalizedKeyRow* begin, NormalizedKeyRow* end, const size_t key_size) {
  vergesort(begin, end, key_size, [key_size](NormalizedKeyRow* fallback_begin, NormalizedKeyRow* fallback_end) {
    boost::sort::pdqsort_branchless(fallback_begin, fallback_end,
                                    [key_size](const NormalizedKeyRow& lhs, const NormalizedKeyRow& rhs) {
                                      return lhs.less_than(rhs, key_size);
                                    });
  });
}

// DuckDB StdSortIfLessThanThreshold: returns true if the range was fully handled (<= 1 row, or sorted by the
// fallback because it is below the threshold).
inline bool ska_pdqsort_if_less_than_threshold(NormalizedKeyRow* begin, NormalizedKeyRow* end, const size_t key_size) {
  const auto row_count = static_cast<size_t>(end - begin);
  if (row_count <= 1) {
    return true;
  }
  if (row_count >= SKA_SORT_STD_SORT_THRESHOLD) {
    return false;
  }
  ska_std_sort_fallback(begin, end, key_size);
  return true;
}

// DuckDB/upstream unroll_loop_four_times.
template <typename Function>
inline void ska_unroll_loop_four_times(NormalizedKeyRow* begin, const size_t iteration_count, const Function& to_call) {
  auto loop_count = iteration_count / 4;
  const auto remainder_count = iteration_count - (loop_count * 4);
  for (; loop_count > 0; --loop_count) {
    to_call(begin);
    ++begin;
    to_call(begin);
    ++begin;
    to_call(begin);
    ++begin;
    to_call(begin);
    ++begin;
  }
  switch (remainder_count) {
    case 3:
      to_call(begin);
      ++begin;
      [[fallthrough]];
    case 2:
      to_call(begin);
      ++begin;
      [[fallthrough]];
    case 1:
      to_call(begin);
      break;
    default:
      break;
  }
}

// True if radix-sorting byte `byte_index` finishes the ordering, i.e., no recursion into the partitions is needed.
inline bool ska_is_last_level(const size_t byte_index, const size_t key_size) {
  return byte_index + 1 >= std::min(sizeof(uint64_t), key_size) && key_size <= sizeof(uint64_t);
}

void ska_american_flag_sort(NormalizedKeyRow* begin, NormalizedKeyRow* end, const size_t byte_index,
                            const size_t key_size) {
  auto partitions = std::array<SkaPartitionInfo, RADIX_BUCKET_SIZE>{};
  for (auto* it = begin; it != end; ++it) {
    ++partitions[prefix_byte_at(*it, byte_index)].count;
  }
  auto remaining_partitions = std::array<uint8_t, RADIX_BUCKET_SIZE>{};
  auto total = size_t{0};
  auto partition_count = size_t{0};
  for (auto bucket = size_t{0}; bucket < RADIX_BUCKET_SIZE; ++bucket) {
    const auto count = partitions[bucket].count;
    if (!count) {
      continue;
    }
    partitions[bucket].offset = total;
    total += count;
    partitions[bucket].next_offset = total;
    remaining_partitions[partition_count] = static_cast<uint8_t>(bucket);
    ++partition_count;
  }

  if (partition_count > 1) {
    auto* current_block_ptr = remaining_partitions.data();
    auto* current_block = &partitions[*current_block_ptr];
    auto* const last_block = remaining_partitions.data() + partition_count - 1;
    auto* it = begin;
    auto* block_end = begin + current_block->next_offset;
    auto* const last_element = end - 1;
    auto done = false;
    while (!done) {
      auto* block = &partitions[prefix_byte_at(*it, byte_index)];
      if (block == current_block) {
        ++it;
        if (it == last_element) {
          break;
        }
        if (it == block_end) {
          while (true) {
            ++current_block_ptr;
            if (current_block_ptr == last_block) {
              done = true;
              break;
            }
            current_block = &partitions[*current_block_ptr];
            if (current_block->offset != current_block->next_offset) {
              break;
            }
          }
          if (!done) {
            it = begin + current_block->offset;
            block_end = begin + current_block->next_offset;
          }
        }
      } else {
        const auto offset = block->offset++;
        std::swap(*it, begin[offset]);
      }
    }
  }

  if (ska_is_last_level(byte_index, key_size)) {
    return;
  }
  auto start_offset = size_t{0};
  for (auto index = size_t{0}; index < partition_count; ++index) {
    const auto end_offset = partitions[remaining_partitions[index]].next_offset;
    if (!ska_pdqsort_if_less_than_threshold(begin + start_offset, begin + end_offset, key_size)) {
      ska_sort_partition(begin + start_offset, begin + end_offset, byte_index + 1, key_size);
    }
    start_offset = end_offset;
  }
}

void ska_byte_sort(NormalizedKeyRow* begin, NormalizedKeyRow* end, const size_t byte_index, const size_t key_size) {
  auto partitions = std::array<SkaPartitionInfo, RADIX_BUCKET_SIZE>{};
  for (auto* it = begin; it != end; ++it) {
    ++partitions[prefix_byte_at(*it, byte_index)].count;
  }
  auto remaining_partitions = std::array<uint8_t, RADIX_BUCKET_SIZE>{};
  auto total = size_t{0};
  auto partition_count = size_t{0};
  for (auto bucket = size_t{0}; bucket < RADIX_BUCKET_SIZE; ++bucket) {
    const auto count = partitions[bucket].count;
    if (count) {
      partitions[bucket].offset = total;
      total += count;
      remaining_partitions[partition_count] = static_cast<uint8_t>(bucket);
      ++partition_count;
    }
    partitions[bucket].next_offset = total;
  }

  // Swap every row of every unfinished partition to the next free slot of its target partition; drop finished
  // partitions from the list; repeat until at most one partition is unfinished (it is then in place, too).
  for (auto *last_remaining = remaining_partitions.data() + partition_count,
            *end_partition = remaining_partitions.data() + 1;
       last_remaining > end_partition;) {
    last_remaining = ska_custom_partition(remaining_partitions.data(), last_remaining, [&](const uint8_t partition) {
      auto& begin_offset = partitions[partition].offset;
      const auto end_offset = partitions[partition].next_offset;
      if (begin_offset == end_offset) {
        return false;
      }
      ska_unroll_loop_four_times(begin + begin_offset, end_offset - begin_offset, [&](NormalizedKeyRow* it) {
        const auto target_partition = prefix_byte_at(*it, byte_index);
        const auto offset = partitions[target_partition].offset++;
        std::swap(*it, begin[offset]);
      });
      return begin_offset != end_offset;
    });
  }

  if (ska_is_last_level(byte_index, key_size)) {
    return;
  }
  for (auto* it = remaining_partitions.data() + partition_count; it != remaining_partitions.data(); --it) {
    const auto partition = it[-1];
    const auto start_offset = (partition == 0) ? size_t{0} : partitions[partition - 1].next_offset;
    const auto end_offset = partitions[partition].next_offset;
    if (!ska_pdqsort_if_less_than_threshold(begin + start_offset, begin + end_offset, key_size)) {
      ska_sort_partition(begin + start_offset, begin + end_offset, byte_index + 1, key_size);
    }
  }
}

// Sorts a partition whose rows share prefix bytes [0, byte_index).
void ska_sort_partition(NormalizedKeyRow* begin, NormalizedKeyRow* end, const size_t byte_index,
                        const size_t key_size) {
  if (byte_index >= std::min(sizeof(uint64_t), key_size)) {
    // Prefix exhausted (only reached for keys longer than 8 bytes): DuckDB's next_sort orders the ties by the full key.
    ska_std_sort_fallback(begin, end, key_size);
    return;
  }
  if (static_cast<size_t>(end - begin) < SKA_SORT_AMERICAN_FLAG_THRESHOLD) {
    ska_american_flag_sort(begin, end, byte_index, key_size);
  } else {
    ska_byte_sort(begin, end, byte_index, key_size);
  }
}

[[maybe_unused]] void ska_sort(NormalizedKeyRow* begin, NormalizedKeyRow* end, const size_t key_size) {
  if (key_size == 0 || ska_pdqsort_if_less_than_threshold(begin, end, key_size)) {
    return;
  }
  ska_sort_partition(begin, end, 0, key_size);
}

// ---------------------------------------------------------------------------------------------------------------------
// Vergesort (run generation). Port of the random-access version of Morwenn/vergesort, which DuckDB v1.4 uses as the
// first stage of its thread-local sort. Vergesort hops through the input in steps of n / log2(n) rows and, at every
// landing point, expands to both sides to find the non-descending or descending run it landed in. Runs of at least
// n / log2(n) rows are kept (descending ones reversed); everything between them is sorted by `fallback`. Finally, all
// sorted segments are merged pairwise with std::inplace_merge. On random input, most probes fail after a few
// comparisons, so vergesort costs roughly one fallback call plus O(log n) comparisons; on presorted input, it is
// linear.
//
// Follows upstream in: the probe/expand loop, the strictness of both run directions (a descending run continues while
// !(a < b), so stretches of equal keys are reversed: unstable), pairwise std::inplace_merge over a std::list of run
// ends, and the n < 128 cutoff.
// Matches DuckDB v1.4.0's vendored third_party/vergesort/vergesort.h (random-access overload), which already takes a
// `fallback` for the unsorted parts and for n < 128 instead of upstream's hard-coded pdqsort.
//
// `fallback(begin, end)` must sort [begin, end).
// ---------------------------------------------------------------------------------------------------------------------
template <typename Fallback>
void vergesort(NormalizedKeyRow* first, NormalizedKeyRow* last, const size_t key_size, const Fallback& fallback) {
  const auto dist = last - first;
  if (dist < static_cast<std::ptrdiff_t>(VERGESORT_MIN_SIZE)) {
    fallback(first, last);
    return;
  }

  const auto less = [key_size](const NormalizedKeyRow& lhs, const NormalizedKeyRow& rhs) {
    return lhs.less_than(rhs, key_size);
  };

  // Limit under which the fallback is used to sort a sub-sequence (upstream: dist / log2(dist)).
  const auto unstable_limit =
      static_cast<std::ptrdiff_t>(dist / static_cast<std::ptrdiff_t>(std::bit_width(static_cast<size_t>(dist)) - 1));

  // End of every sorted segment, in input order.
  auto runs = std::list<NormalizedKeyRow*>{};

  // Beginning of an unsorted partition, or `last` if there is none.
  auto* begin_unstable = last;

  auto* current = first;
  auto* next = first + 1;

  while (true) {
    // Beginning of the current sequence.
    auto* const begin_range = current;

    // If the rest of the input is not long enough to hold a run we would keep, treat it as unsorted.
    if (last - next <= unstable_limit) {
      if (begin_unstable == last) {
        begin_unstable = begin_range;
      }
      break;
    }

    // Set backward iterators.
    current += unstable_limit;
    next += unstable_limit;

    // Set forward iterators.
    auto* current2 = current;
    auto* next2 = next;

    if (less(*next, *current)) {
      // Found a decreasing sequence: move the iterators to the limits of the sequence.
      do {
        --current;
        --next;
        if (less(*current, *next)) {
          break;
        }
      } while (current != begin_range);
      if (less(*current, *next)) {
        ++current;
      }

      ++current2;
      ++next2;
      while (next2 != last) {
        if (less(*current2, *next2)) {
          break;
        }
        ++current2;
        ++next2;
      }

      // Check whether we found a big enough sorted sequence.
      if (next2 - current >= unstable_limit) {
        std::reverse(current, next2);
        if (current != begin_range && begin_unstable == last) {
          begin_unstable = begin_range;
        }
        if (begin_unstable != last) {
          fallback(begin_unstable, current);
          runs.push_back(current);
          begin_unstable = last;
        }
        runs.push_back(next2);
      } else if (begin_unstable == last) {
        // Remember the beginning of the unsorted sequence.
        begin_unstable = begin_range;
      }
    } else {
      // Found an increasing sequence: move the iterators to the limits of the sequence.
      do {
        --current;
        --next;
        if (less(*next, *current)) {
          break;
        }
      } while (current != begin_range);
      if (less(*next, *current)) {
        ++current;
      }

      ++current2;
      ++next2;
      while (next2 != last) {
        if (less(*next2, *current2)) {
          break;
        }
        ++current2;
        ++next2;
      }

      // Check whether we found a big enough sorted sequence.
      if (next2 - current >= unstable_limit) {
        if (current != begin_range && begin_unstable == last) {
          begin_unstable = begin_range;
        }
        if (begin_unstable != last) {
          fallback(begin_unstable, current);
          runs.push_back(current);
          begin_unstable = last;
        }
        runs.push_back(next2);
      } else if (begin_unstable == last) {
        // Remember the beginning of the unsorted sequence.
        begin_unstable = begin_range;
      }
    }

    if (next2 == last) {
      break;
    }

    current = next2;
    next = next2 + 1;
  }

  if (begin_unstable != last) {
    // If there are unsorted elements left, sort them.
    runs.push_back(last);
    fallback(begin_unstable, last);
  }

  if (runs.size() < 2) {
    return;
  }

  // Merge runs pairwise until there is only one run left.
  do {
    auto* begin = first;
    for (auto it = runs.begin(); it != runs.end() && it != std::prev(runs.end()); ++it) {
      std::inplace_merge(begin, *it, *std::next(it), less);
      // Remove the middle iterator and advance.
      it = runs.erase(it);
      begin = *it;
    }
  } while (runs.size() > 1);
}

// END_SORT_KERNELS (marker for standalone kernel tests)

// BEGIN_MERGE_KERNELS (marker for standalone kernel tests)

/**
 * Merge k sorted runs of NormalizedKeyRows into a single RowIDPosList using a loser tree.
 * tree[0] holds the index of the run with the overall smallest head element, internal nodes 1 .. leaf_count - 1 each
 * hold the run that lost the match played at that node, and leaf j conceptually sits at index leaf_count + j (leaves
 * are not stored; the current head of each run is tracked in a separate cursor array). After outputting the winner
 * and advancing its cursor, only the losers stored on the winner's leaf-to-root path can beat the new head, so a
 * replay costs exactly ceil(log2(k)) comparisons and one array access per level, without any sibling lookups. The
 * merge thus performs O(n * log(k)) comparisons overall but reads and writes every row exactly once.
 */
// Writes exactly `row_count` RowIDs, in sorted order, into `output` (fusing the extraction step; the caller points
// `output` at the partition's slice of the final position list).
[[maybe_unused]] void merge_partition_of_sorted_runs(const std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>& runs,
                                    const size_t key_size, const size_t row_count, RowID* output) {
  const auto run_count = runs.size();
  DebugAssert(run_count > 0, "Expected at least one run.");

  // Shortcut: a single run is already fully sorted.
  if (run_count == 1) {
    for (const auto* row = runs[0].first; row != runs[0].second; ++row) {
      *output++ = row->row_id;
    }
    return;
  }

  // Pad the number of leaves to the next power of two so that the implicit tree indexing stays trivial. Padded runs
  // are empty and therefore permanently exhausted; they sink to the bottom of the tree and never win.
  const auto leaf_count = std::bit_ceil(run_count);

  auto heads = std::vector<const NormalizedKeyRow*>(leaf_count, nullptr);
  auto ends = std::vector<const NormalizedKeyRow*>(leaf_count, nullptr);
  for (auto run_index = size_t{0}; run_index < run_count; ++run_index) {
    heads[run_index] = runs[run_index].first;
    ends[run_index] = runs[run_index].second;
  }

  // Returns true if run lhs wins the match against run rhs (i.e., its head element sorts first). Exhausted runs
  // always lose against non-exhausted runs. Ties (equal keys or two exhausted runs) are broken by the run index,
  // which makes the merge deterministic and stable with respect to the run order.
  const auto beats = [&](const size_t lhs, const size_t rhs) {
    const auto lhs_exhausted = heads[lhs] == ends[lhs];
    const auto rhs_exhausted = heads[rhs] == ends[rhs];
    if (lhs_exhausted || rhs_exhausted) {
      return !lhs_exhausted || (rhs_exhausted && lhs < rhs);
    }
    if (heads[lhs]->less_than(*heads[rhs], key_size)) {
      return true;
    }
    if (heads[rhs]->less_than(*heads[lhs], key_size)) {
      return false;
    }
    return lhs < rhs;
  };

  // Build the tree bottom-up in O(k): play all matches, propagate the winners upward, and store the losers.
  auto tree = std::vector<size_t>(leaf_count, size_t{0});
  auto winners = std::vector<size_t>(2 * leaf_count, size_t{0});
  for (auto leaf = size_t{0}; leaf < leaf_count; ++leaf) {
    winners[leaf_count + leaf] = leaf;
  }
  for (auto node = leaf_count - 1; node >= 1; --node) {
    const auto left = winners[2 * node];
    const auto right = winners[(2 * node) + 1];
    winners[node] = beats(left, right) ? left : right;
    tree[node] = (winners[node] == left) ? right : left;
  }
  tree[0] = winners[1];

  // Repeatedly output the winner's head, advance the winner's cursor, and replay the matches on its leaf-to-root
  // path: whenever a stored loser beats the new candidate, they swap places and the old loser moves up.
  for (auto output_index = size_t{0}; output_index < row_count; ++output_index) {
    const auto winner = tree[0];
    DebugAssert(heads[winner] != ends[winner], "Winning run must not be exhausted while rows are left to merge.");
    *output++ = heads[winner]->row_id;
    ++heads[winner];

    auto candidate = winner;
    for (auto node = (leaf_count + winner) / 2; node >= 1; node /= 2) {
      if (beats(tree[node], candidate)) {
        std::swap(tree[node], candidate);
      }
    }
    tree[0] = candidate;
  }
}

// DuckDB v1.4.0's actual partition merge (SortedRunMergerLocalState::TemplatedMergePartition): concatenate the
// partition's slice of every (non-empty) run into one buffer and sort it again. "Seems counter-intuitive to re-sort
// instead of merging, but modern sorting algorithms detect and merge": vergesort finds the slices as runs (if each has
// at least n / log2(n) rows; shorter ones are pdqsorted) and merges them pairwise with std::inplace_merge, i.e., a
// cascaded two-way merge over a cache-resident buffer. With a single active run, the slice is already sorted and the
// sort is skipped. Writes exactly `row_count` RowIDs, in sorted order, into `output`.
// Deviation: DuckDB reuses one buffer per thread across partitions; here each partition allocates its own.
[[maybe_unused]] void merge_partition_by_resorting(
    const std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>& runs, const size_t key_size,
    const size_t row_count, RowID* output) {
  auto buffer = uninitialized_vector<NormalizedKeyRow>(row_count);
  auto* buffer_end = buffer.data();
  for (const auto& [run_begin, run_end] : runs) {
    buffer_end = std::copy(run_begin, run_end, buffer_end);
  }
  DebugAssert(buffer_end == buffer.data() + row_count, "Partition slices must add up to the partition size.");

  if (runs.size() > 1) {
    // Same routine as ska sort's StdSortFallback: vergesort with pdqsort_branchless, full comparator.
    ska_std_sort_fallback(buffer.data(), buffer_end, key_size);
  }
  for (const auto* row = buffer.data(); row != buffer_end; ++row) {
    *output++ = row->row_id;
  }
}

// Merges one output partition, given the partition's slice of every run that contributes to it.
[[maybe_unused]] void merge_partition(const std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>& runs,
                     const size_t key_size, const size_t row_count, RowID* output) {
  if constexpr (MERGE_ALGORITHM == MergeAlgorithm::ConcatVergesort) {
    merge_partition_by_resorting(runs, key_size, row_count, output);
  } else {
    merge_partition_of_sorted_runs(runs, key_size, row_count, output);
  }
}

// Output offsets of the merge partitions: partition p covers merged positions [offsets[p], offsets[p + 1]). Every
// partition holds at least one row.
std::vector<size_t> compute_merge_partition_offsets(const size_t row_count, const size_t worker_count) {
  auto offsets = std::vector<size_t>{};
  if constexpr (MERGE_PARTITIONING == MergePartitioning::FixedSize) {
    const auto partition_size = (worker_count == 1) ? MERGE_PARTITION_SIZE_SINGLE_THREADED : MERGE_PARTITION_SIZE;
    const auto partition_count = div_ceil(row_count, partition_size);
    offsets.reserve(partition_count + 1);
    for (auto partition = size_t{0}; partition < partition_count; ++partition) {
      offsets.push_back(partition * partition_size);
    }
  } else {
    const auto partition_count = std::clamp(worker_count, size_t{1}, row_count);
    offsets.reserve(partition_count + 1);
    for (auto partition = size_t{0}; partition < partition_count; ++partition) {
      offsets.push_back(row_count * partition / partition_count);
    }
  }
  offsets.push_back(row_count);
  return offsets;
}

// K-way Merge Path: find how many elements of each run fall in the first `advance_by` merged outputs, i.e. the flat
// frontier. Lower-run-index breaks ties, matching merge_partition_of_sorted_runs. NOTE: the peek is offset+step-1
// (last element TAKEN), not the blog's offset+delta -- the latter is off-by-one on the flat-frontier condition.
//
// Every boundary is computed independently from zero, so the P-1 internal boundaries are mutually independent and can
// be computed in parallel, one task each (DuckDB k-way merge-path design). This costs more total work than seeding
// each frontier from the previous one (which is O(N) overall but strictly sequential), and that is the trade: the
// merge path is no longer an Amdahl term that grows with the partition count.
std::vector<size_t> compute_intersections(
    const std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>& sorted_runs, const size_t key_size,
    size_t advance_by) {
  const auto run_count = sorted_runs.size();
  auto intersections = std::vector<size_t>(run_count, 0);

  while (advance_by != 0) {
    const auto delta = div_ceil(advance_by, run_count);

    auto min_idx = run_count;  // "unset" sentinel so exhausted runs can be skipped
    const NormalizedKeyRow* min_val = nullptr;
    for (auto run_idx = size_t{0}; run_idx < run_count; ++run_idx) {
      const auto length = static_cast<size_t>(sorted_runs[run_idx].second - sorted_runs[run_idx].first);
      if (intersections[run_idx] >= length) {
        continue;  // exhausted run is not eligible
      }
      const auto step = std::min(delta, length - intersections[run_idx]);
      // peek at the LAST element this advance takes (offset+step-1)
      const auto* val = sorted_runs[run_idx].first + intersections[run_idx] + step - 1;
      // Ascending scan keeps the lowest index on ties, so only a strictly smaller key replaces the best.
      if (min_idx == run_count || val->less_than(*min_val, key_size)) {
        min_idx = run_idx;
        min_val = val;
      }
    }

    const auto step = std::min(delta, static_cast<size_t>(sorted_runs[min_idx].second - sorted_runs[min_idx].first) -
                                          intersections[min_idx]);
    intersections[min_idx] += step;
    advance_by -= step;
  }
  return intersections;
}

// END_MERGE_KERNELS (marker for standalone kernel tests)

// Number of active workers of the scheduler. Used as the number of sorted runs (one per worker, as DuckDB generates
// one thread-local sorted run per thread) and, with MergePartitioning::PerWorker, as the number of merge partitions. Falls back to 1 when no worker-based scheduler is set,
// i.e., single-threaded execution produces one run and needs no merge. Never exceeds row_count, so every run and every
// partition holds at least one row.
size_t determine_worker_count(const size_t row_count) {
  auto worker_count = size_t{1};
  if (const auto node_queue_scheduler = std::dynamic_pointer_cast<NodeQueueScheduler>(Hyrise::get().scheduler())) {
    worker_count = static_cast<size_t>(node_queue_scheduler->active_worker_count());
  }
  return std::clamp(worker_count, size_t{1}, row_count);
}

// Merge path for the k-way merge: compute the partition boundaries only, so that this phase can be timed separately
// from the merge itself (OperatorSteps::MergePath vs. the merge step).
//
// boundaries[p][run] = elements of `run` consumed by output position partition_offsets[p]. Two consecutive boundaries
// bound one output partition. The first and last boundary are known without any comparisons; each internal one is
// computed from zero in its own task, so the whole phase runs at the parallelism of the scheduler. The tasks write to
// distinct elements of an already-sized vector, so no synchronization is needed.
// Deviation from DuckDB v1.4.0: DuckDB seeds each partition's search with the previous partition's boundary (a chain
// of dependent searches, each bounded by the partition size); here every boundary starts from zero.
std::vector<std::vector<size_t>> compute_merge_path_boundaries(
    const std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>& runs, const size_t key_size,
    const std::vector<size_t>& partition_offsets) {
  auto boundaries = std::vector<std::vector<size_t>>();
  if (partition_offsets.size() < 2 || partition_offsets.back() == 0) {
    return boundaries;
  }
  const auto partition_count = partition_offsets.size() - 1;

  const auto run_count = runs.size();

  boundaries.resize(partition_count + 1);
  boundaries.front() = std::vector<size_t>(run_count, 0);
  boundaries.back() = std::vector<size_t>(run_count);
  for (auto run = size_t{0}; run < run_count; ++run) {
    boundaries.back()[run] = static_cast<size_t>(runs[run].second - runs[run].first);
  }

  if (partition_count == 1) {
    return boundaries;  // a single partition needs no internal boundary
  }

  auto boundary_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  boundary_tasks.reserve(partition_count - 1);
  for (auto partition = size_t{1}; partition < partition_count; ++partition) {
    boundary_tasks.emplace_back(std::make_shared<JobTask>([&, partition]() {
      boundaries[partition] = compute_intersections(runs, key_size, partition_offsets[partition]);
    }));
  }
  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(boundary_tasks);

  return boundaries;
}

// Parallel k-way merge: merge each output partition delimited by `boundaries` independently (MERGE_ALGORITHM),
// writing RowIDs straight into that partition's slice of the position list. The boundaries are precomputed by
// compute_merge_path_boundaries so that the merge path is its own phase.
RowIDPosList merge_partitions(const std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>& runs,
                              const size_t key_size, const size_t row_count,
                              const std::vector<size_t>& partition_offsets,
                              const std::vector<std::vector<size_t>>& boundaries) {
  auto position_list = RowIDPosList(row_count);
  if (row_count == 0) {
    return position_list;
  }

  const auto run_count = runs.size();
  DebugAssert(boundaries.size() >= 2, "Expected at least one partition for a non-empty input.");
  const auto partitions_count = boundaries.size() - 1;

  // Merge each partition independently and in parallel, writing RowIDs straight into its slice of position_list.
  auto merge_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  merge_tasks.reserve(partitions_count);
  for (auto partition = size_t{0}; partition < partitions_count; ++partition) {
    merge_tasks.emplace_back(std::make_shared<JobTask>([&, partition]() {
      const auto out_begin = partition_offsets[partition];
      const auto out_end = partition_offsets[partition + 1];
      // #2: skip runs that contribute nothing to this partition, so the loser tree is only as deep as the live runs.
      auto sub_runs = std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>();
      sub_runs.reserve(run_count);
      for (auto run = size_t{0}; run < run_count; ++run) {
        const auto* sub_begin = runs[run].first + boundaries[partition][run];
        const auto* sub_end = runs[run].first + boundaries[partition + 1][run];
        if (sub_begin != sub_end) {
          sub_runs.emplace_back(sub_begin, sub_end);
        }
      }
      if (!sub_runs.empty()) {
        merge_partition(sub_runs, key_size, out_end - out_begin, position_list.data() + out_begin);
      }
    }));
  }
  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(merge_tasks);
  return position_list;
}


// Map signed to unsigned data types with same number of bytes (e.g., int32_t to uint32_t).
template <typename T>
// bool and char are arithmetic types but are not supported.
  requires(std::is_arithmetic_v<T> && !std::is_same_v<T, bool> && !std::is_same_v<T, char>)
auto to_unsigned(T value) {
  if constexpr (std::is_same_v<decltype(value), int32_t> || std::is_same_v<decltype(value), float>) {
    return std::bit_cast<uint32_t>(value);
  } else if constexpr (std::is_same_v<decltype(value), int64_t> || std::is_same_v<decltype(value), double>) {
    return std::bit_cast<uint64_t>(value);
  }
}

/**
 * Stores the result of scanning all values of a segment. For integer and floats this only contains the encoding_width,
 * while string also contains information about the number of bytes required to encode the long index and the length of
 * the string.
 *
 * After scanning all segment's results of a column will be merged into a single result.
 */
struct ScanResult {
  // Maximum number of bytes required to encode a value.
  size_t encoding_width = 0;
  // Number of extra bytes required to encode the length of an string.
  size_t string_len_extra_width = 0;
  // Extra bytes required to encode the index into the long string array.
  size_t long_width = 0;
  // The segment/column contains a null value.
  bool nullable = false;
  // List of long strings. They will be sorted after merging all segments of a column.
  std::vector<pmr_string> long_strings;

  // Returns number of bytes required to encode all scanned values. Includes the extra byte for null values.
  size_t width() const {
    return encoding_width + ((long_strings.empty()) ? 0 : long_width) + string_len_extra_width + ((nullable) ? 1 : 0);
  }

  // Merge the results of two segments in place.
  ScanResult merge(ScanResult& other) {
    const auto old_size = long_strings.size();
    long_strings.resize(old_size + other.long_strings.size());
    auto begin = std::next(long_strings.begin(), static_cast<int64_t>(old_size));
    std::ranges::move(other.long_strings, begin);
    other.long_strings.clear();
    // Calculate number of bytes required to encode long string offsets. Also account for the extra element to encode
    // shorter strings.
    const auto encoded_width = std::max(encoding_width, other.encoding_width);
    const auto long_width = sizeof(uint64_t) - (std::countl_zero(long_strings.size() + 1) / size_t{8});
    return {
        .encoding_width = encoded_width,
        .string_len_extra_width = std::max(string_len_extra_width, other.string_len_extra_width),
        .long_width = long_width,
        .nullable = nullable || other.nullable,
        .long_strings = std::move(long_strings),
    };
  }
};

/**
 * Gather information about the values stored inside each column. This includes the number of bytes required to encode
 * the normalized keys and lists of long strings.
 */
template <typename ColumnDataType>
ScanResult scan_column(const AbstractSegment& segment) {
  auto result = ScanResult();
  segment_with_iterators<ColumnDataType>(segment, [&](auto it, const auto& end) {
    for (; it != end; ++it) {
      const auto& segment_position = *it;
      if (segment_position.is_null()) {
        result.nullable = true;
        continue;
      }

      if constexpr (std::is_same_v<ColumnDataType, pmr_string>) {
        const auto& value = segment_position.value();
        const auto size = std::min(value.size(), STRING_CUTOFF);
        result.encoding_width = std::max(result.encoding_width, size);
        result.string_len_extra_width = sizeof(uint64_t) - (std::countl_zero(result.encoding_width) / size_t{8});

        if (value.size() >= STRING_CUTOFF) {
          result.long_strings.push_back(value);
        }
      } else {
        const auto& value = segment_position.value();
        if constexpr (std::is_same_v<ColumnDataType, int32_t> || std::is_same_v<ColumnDataType, int64_t>) {
          using UnsignedColumnDataType = decltype(to_unsigned(ColumnDataType{}));
          static_assert(std::is_unsigned_v<UnsignedColumnDataType>, "Can not convert column data type to unsigned.");
          // Normally, integers are encoded by preserven their full width (i.e., a 32-bit integer will be encoded with
          // 4 bytes). The number of required can be reduced, if for all values only the least significant bits are
          // used.
          //
          // Example for 32-bit:
          //
          // Number | Hex Representation | Number of dropped bytes | Shortened Int | Used Bytes
          // -------|--------------------|-------------------------|---------------|------------
          //   -42  | 0xFFFFFFd6         | 3                       | 0xd6          | 1
          //    42  | 0x0000002a         | 3                       | 0x2a          | 1
          //   255  | 0x000000ff         | 2                       | 0x00ff        | 2
          constexpr auto BASE_BYTE_COUNT = sizeof(UnsignedColumnDataType);
          if (value < 0) {
            result.encoding_width = std::max(
                result.encoding_width, BASE_BYTE_COUNT - (std::countl_one<UnsignedColumnDataType>(value) - 1) / 8);
          } else {
            result.encoding_width = std::max(
                result.encoding_width, BASE_BYTE_COUNT - (std::countl_zero<UnsignedColumnDataType>(value) - 1) / 8);
          }
        } else if constexpr (std::is_same_v<ColumnDataType, float>) {
          result.encoding_width = 4;
        } else if constexpr (std::is_same_v<ColumnDataType, double>) {
          result.encoding_width = 8;
        }
      }
    }
  });
  return result;
}

// Swap byte order. Should be replaced with C++23's std::byteswap if possible.
auto byteswap(std::unsigned_integral auto value) {
  auto* uint_bytes = reinterpret_cast<std::byte*>(&value);
  for (auto start = uint_bytes, end = uint_bytes + sizeof(decltype(value)) - 1; start < end; ++start, --end) {
    std::swap(*start, *end);
  }
  return value;
}

// Copy an integer to the byte array. To ensure the encoded integer is comparable with memcmp, the endianess of the
// encoded integer is changed to big-endian. In addition, it will take the number of bytes necessary to encode this
// integer, because of the variable length encoding of int32_t and uint32_t (see materialization and scanning).
void copy_uint_to_byte_array(std::byte* byte_array, std::unsigned_integral auto uint,
                             size_t len = sizeof(decltype(uint))) {
  if constexpr (std::endian::native == std::endian::little) {
    uint = byteswap(uint);
  } else if constexpr (std::endian::native != std::endian::big) {
    Fail("Mixed-endian is unsupported.");
  }
  const auto* uint_byte_array = reinterpret_cast<std::byte*>(&uint);
  memcpy(byte_array, uint_byte_array + (sizeof(decltype(uint)) - len), len);
}

using NormalizedKeyIter = NormalizedKeyRow*;

// Append segment values as byte array to the normalized keys. Expects that the normalized_key_iter is valid for
// each segment's values.
//
// Parameters:
// @param segment              Segment to encode values from
// @param offset               Offset into the normalized key. This depends on the order of columns.
// @param expected_width       The length of a normalized key in bytes.
// @param ascending            Sort normalized keys in ascending order.
// @param column_info          Information gather while scanning the input table.
// @param nulls_first          Put null values to the start of the normalized key order else to the back.
// @param normalized_key_iter  Iterator to the normalized keys.
template <typename ColumnDataType>
void materialize_segment_as_normalized_keys(const AbstractSegment& segment, const size_t offset, const bool ascending,
                                            const ScanResult& column_info, const bool nulls_first,
                                            NormalizedKeyIter normalized_key_iter) {
  // Normalized keys are ordered in ascendingly by default. The modifier is applied to invert this order.
  const auto order_modifier = (ascending) ? std::byte{0x00} : std::byte{0xFF};
  const auto order_modifier_64bit = (ascending) ? uint64_t{0x00} : std::numeric_limits<uint64_t>::max();

  const auto normalized_null_value = ((nulls_first) ? std::byte{0x00} : std::byte{0xFF});
  const auto normalized_non_null_value = ((nulls_first) ? std::byte{0xFF} : std::byte{0x00});
  segment_with_iterators<ColumnDataType>(segment, [&](auto it, const auto& end) {
    while (it != end) {
      const auto segment_position = *it;
      DebugAssert(column_info.nullable || !segment_position.is_null(),
                  "Segment must be nullable or contain no null values.");
      auto* normalized_key_start = normalized_key_iter->key_head + offset;

      // Encode the null byte for nullable segments. This byte is used to order null vs. non-null values (e.g.
      // put them to the front or end depending on the specified null order).
      if (column_info.nullable && segment_position.is_null()) {
        *(normalized_key_start++) = normalized_null_value;
        // Initialize actual key by setting all bytes to 0.
        for (auto counter = size_t{0}; counter < column_info.width() - 1; ++counter) {
          *normalized_key_start = std::byte{0};
          ++normalized_key_start;
        }
        DebugAssert(normalized_key_start == normalized_key_iter->key_head + offset + column_info.width(),
                    "Encoded unexpected number of bytes.");
        ++it, ++normalized_key_iter;
        continue;
      }
      if (column_info.nullable) {
        *normalized_key_start = normalized_non_null_value;
        ++normalized_key_start;
      }

      const auto& value = segment_position.value();

      // Normalize value and encode to byte array.
      if constexpr (std::is_same_v<ColumnDataType, pmr_string>) {
        // String values are encoded by copying all bytes of the string to the normalized key and filling the remaing
        // bytes with zero values. Because we want to avoid padding for very long strings, we cut of the long string
        // and replace their tail with a offset into an presorted array. In addition, we also need to account for
        // null bytes in strings. Therefore, the length of the strings is appended in the end. The resulting
        // representation looks as follows:
        //
        // String representation: of "Hello, World!" and the longest string has 16 bytes.
        //
        // | Encoded String                                  | Long String Offset | Length |
        // | 48 65 6c 6c 6f 2c 20 57 6f 72 6c 6f 21 00 00 00 | 00                 | 0d     |
        //
        // Now lets assume the long string cut-off is after 8 bytes and "Hello, World!" is the first of all long
        // strings:
        //
        // | Encoded String          | Long String Offset | Length |
        // | 48 65 6c 6c 6f 2c 20 57 | 01                 | 08     |
        //
        // We can see two things:
        //
        // - The long string offset is indexed with 1, because 0 reserved for all shorter strings, and
        // - the length is capped to the encoded string length

        for (const auto chr : value | std::views::take(column_info.encoding_width)) {
          *normalized_key_start = static_cast<std::byte>(chr) ^ order_modifier;
          ++normalized_key_start;
        }

        // Add null bytes to pad values to correct size. (All keys must have the same size)
        for (auto counter = segment_position.value().size(); counter < column_info.encoding_width; ++counter) {
          *normalized_key_start = std::byte{0} ^ order_modifier;
          ++normalized_key_start;
        }

        // If long strings are present, put an offset into the long strings array after the encoded string. This offset
        // will start with one, because the zero-offset is reserved for short strings.
        if (!column_info.long_strings.empty()) {
          if (value.size() < STRING_CUTOFF) {
            copy_uint_to_byte_array(normalized_key_start, uint64_t{0}, column_info.long_width);
          } else {
            const auto iter = std::ranges::lower_bound(column_info.long_strings, value);
            DebugAssert(iter != column_info.long_strings.end(), "Could not find strings.");
            const auto index = std::distance(column_info.long_strings.begin(), iter);
            DebugAssert(index >= 0, "Invalid element.");
            copy_uint_to_byte_array(normalized_key_start, static_cast<uint64_t>(index + 1), column_info.long_width);
          }
          normalized_key_start += column_info.long_width;
        } else {
          DebugAssert(value.size() <= STRING_CUTOFF, "String must be smaller than the cut off size.");
        }

        DebugAssert(column_info.string_len_extra_width > 0, "Missing extra width.");
        copy_uint_to_byte_array(normalized_key_start, std::min(value.size(), STRING_CUTOFF),
                                column_info.string_len_extra_width);
        normalized_key_start += column_info.string_len_extra_width;
      } else if constexpr (std::is_same_v<ColumnDataType, int32_t> || std::is_same_v<ColumnDataType, int64_t>) {
        using UnsignedColumnDataType = decltype(to_unsigned(ColumnDataType{}));
        static_assert(std::is_unsigned_v<UnsignedColumnDataType>, "Can not convert column data type to unsigned.");

        // Encode numeric values to a byte array, because we want to compare these values we need to ensure that
        // the order is consistent after the conversion. Because of that, we will set the null value to half of the
        // numeric space. While this can be done by setting the highest bit to 1 for all positive values, negative
        // values are encoded as Two's complement and therefore need to be inverted. Because we use var int encoding,
        // the highest bit is determined by expected encoding length.
        //
        // Examples for int32_t:
        //
        // Number | Hex Representation | Unsinged (full) Representation | Unsigned (variable) Representation
        // -------|--------------------|--------------------------------|-----------------------------------
        //   -42  | 0xFFFFFFd6         | 0x7FFFFFd6                     | 0x56
        //    42  | 0x0000002a         | 0x8000002a                     | 0xaa
        //   255  | 0x000000ff         | 0x800000ff                     | 0x80ff

        auto unsigned_value = to_unsigned<ColumnDataType>(value);
        unsigned_value ^= UnsignedColumnDataType{1} << ((column_info.encoding_width * 8) - 1);
        unsigned_value ^= static_cast<UnsignedColumnDataType>(order_modifier_64bit);
        copy_uint_to_byte_array(normalized_key_start, unsigned_value, column_info.encoding_width);
        normalized_key_start += column_info.encoding_width;
      } else if constexpr (std::is_same_v<ColumnDataType, float> || std::is_same_v<ColumnDataType, double>) {
        using UnsignedColumnDataType = decltype(to_unsigned(ColumnDataType{value}));
        static_assert(std::is_unsigned_v<UnsignedColumnDataType>, "Can not convert column data type to unsigned.");

        auto unsigned_value = to_unsigned<ColumnDataType>(ColumnDataType{value});
        if (value < 0) {
          unsigned_value ^= std::numeric_limits<UnsignedColumnDataType>::max();
        } else {
          unsigned_value |= UnsignedColumnDataType{1} << ((sizeof(UnsignedColumnDataType) * 8) - 1);
        }

        unsigned_value = byteswap(unsigned_value);
        unsigned_value ^= static_cast<UnsignedColumnDataType>(order_modifier_64bit);
        memcpy(normalized_key_start, &unsigned_value, sizeof(UnsignedColumnDataType));
        normalized_key_start += sizeof(UnsignedColumnDataType);
      } else {
        Fail(std::format("Cannot encode values of type '{}'.", typeid(ColumnDataType).name()));
      }
      DebugAssert(normalized_key_start == normalized_key_iter->key_head + offset + column_info.width(),
                  "Encoded unexpected number of bytes.");
      ++it, ++normalized_key_iter;
    }
  });
}

}  // namespace

namespace hyrise {
Sort::Sort(const std::shared_ptr<const AbstractOperator>& input_operator,
           const std::vector<SortColumnDefinition>& sort_definitions, const ChunkOffset output_chunk_size,
           const ForceMaterialization force_materialization)
    : AbstractReadOnlyOperator(OperatorType::Sort, input_operator, nullptr,
                               std::make_unique<OperatorPerformanceData<OperatorSteps>>()),
      _sort_definitions(sort_definitions),
      _output_chunk_size(output_chunk_size),
      _force_materialization(force_materialization) {
  DebugAssert(!_sort_definitions.empty(), "Expected at least one sort criterion.");
}

const std ::vector<SortColumnDefinition>& Sort::sort_definitions() const {
  return _sort_definitions;
}

const std::string& Sort::name() const {
  static const auto name = std::string{"Sort"};
  return name;
}

std::shared_ptr<AbstractOperator> Sort::_on_deep_copy(
    const std::shared_ptr<AbstractOperator>& copied_left_input,
    const std::shared_ptr<AbstractOperator>& /*copied_right_input*/,
    std::unordered_map<const AbstractOperator*, std::shared_ptr<AbstractOperator>>& /*copied_ops*/) const {
  return std::make_shared<Sort>(copied_left_input, _sort_definitions, _output_chunk_size, _force_materialization);
}

void Sort::_on_set_parameters(const std::unordered_map<ParameterID, AllTypeVariant>& parameters) {}

// W1 experiment: with HYRISE_SORT_FREE_BEFORE_WRITE_OUT set (and not "0"), all sort buffers are released before the
// output table is written, so that the write-out runs without the sort's live memory. Off by default.
namespace {

bool free_sort_buffers_before_write_out() {
  static const auto enabled = []() {
    const auto* value = std::getenv("HYRISE_SORT_FREE_BEFORE_WRITE_OUT");
    return value != nullptr && std::string_view{value} != "0";
  }();
  return enabled;
}

}  // namespace

std::shared_ptr<const Table> Sort::_on_execute() {
  auto timer = Timer{};
  const auto& input_table = left_input_table();

  for (const auto& column_sort_definition : _sort_definitions) {
    Assert(column_sort_definition.column != INVALID_COLUMN_ID, "Sort: Invalid column in sort definition");
    Assert(column_sort_definition.column < input_table->column_count(),
           "Sort: Column ID is greater than table's column count.");
  }

  if (input_table->row_count() == 0) {
    if (_force_materialization == ForceMaterialization::Yes && input_table->type() == TableType::References) {
      return Table::create_dummy_table(input_table->column_definitions());
    }
    return input_table;
  }

  auto sorted_table = std::shared_ptr<Table>{};

  // const auto init_time = timer.lap();
  timer.lap();

  // Scan all chunks for the maximum number of bytes necessary to represent all column values. The scanning is
  // done in parallel on multiple threads.

  const auto search_column_count = _sort_definitions.size();
  const auto chunk_count = input_table->chunk_count();

  auto chunk_stats = std::vector<std::vector<ScanResult>>(search_column_count, std::vector<ScanResult>(chunk_count));

  auto contains_string_column = false;
  auto scan_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  scan_tasks.reserve(search_column_count * chunk_count);

  for (auto column_index = size_t{0}; column_index < search_column_count; ++column_index) {
    const auto column_id = _sort_definitions[column_index].column;
    const auto column_data_type = input_table->column_data_type(column_id);
    resolve_data_type(column_data_type, [&](auto type) {
      using ColumnDataType = typename decltype(type)::type;

      contains_string_column = contains_string_column || std::is_same_v<ColumnDataType, pmr_string>;

      if constexpr (std::is_same_v<ColumnDataType, float> || std::is_same_v<ColumnDataType, double>) {
        // Always the same with.
        const auto column_is_nullable = input_table->column_is_nullable(column_id);
        for (auto chunk_id = ChunkID{0}; chunk_id < chunk_count; ++chunk_id) {
          chunk_stats[column_index][chunk_id].encoding_width = sizeof(ColumnDataType);
          chunk_stats[column_index][chunk_id].nullable = column_is_nullable;
        }
      } else {
        // Elements may have different size.
        for (auto chunk_id = ChunkID{0}; chunk_id < chunk_count; ++chunk_id) {
          scan_tasks.emplace_back(std::make_shared<JobTask>([&, column_id, column_index, chunk_id]() {
            const auto segment = input_table->get_chunk(chunk_id)->get_segment(column_id);
            chunk_stats[column_index][chunk_id] = scan_column<ColumnDataType>(*segment);
          }));
        }
      }
    });
  }

  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(scan_tasks);

  auto column_stats = std::vector<ScanResult>(search_column_count, ScanResult{});
  auto normalized_key_size = size_t{0};
  for (auto column_index = size_t{0}; column_index < search_column_count; ++column_index) {
    const auto column_id = _sort_definitions[column_index].column;
    auto aggregated_stats = std::accumulate(chunk_stats[column_index].begin(), chunk_stats[column_index].end(),
                                            ScanResult{}, [](ScanResult result, ScanResult& chunk) {
                                              return result.merge(chunk);
                                            });
    Assert(aggregated_stats.width() > 0, std::format("Invalid width for column {}.", static_cast<uint16_t>(column_id)));
    normalized_key_size += aggregated_stats.width();
    column_stats[column_index] = std::move(aggregated_stats);
  }

  auto sort_long_string_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  sort_long_string_tasks.reserve(search_column_count);
  for (auto column_id = ColumnID{0}; column_id < search_column_count; ++column_id) {
    // Only spawn task for sorting if their is actually something to sort.
    if (column_stats[column_id].long_strings.size() > 1) {
      sort_long_string_tasks.emplace_back(std::make_shared<JobTask>([column_id, &column_stats]() {
        auto& long_strings = column_stats[column_id].long_strings;
        boost::sort::pdqsort(long_strings.begin(), long_strings.end());
      }));
    }
  }
  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(sort_long_string_tasks);

  const auto padded_key_size = ((normalized_key_size + 3) / 4) * 4;

  // No lap here: the column scan above (encoding widths, nullability, long strings) and the key encoding below are
  // both charged to OperatorSteps::KeyMaterialization.

  // Convert the columnar layout into a row layout for better sorting. This is done by encoding all sorted columns
  // into an array of bytes. These rows can be compared using memcmp.

  // UVector is used instead of std::vector, because std:uvector.resize() not only allocates the necessary memory but
  // also initializes all elements. This is not necessary, as we initialize all elements in parallel as part of the
  // next step. The performance improves by about 10%.
  auto materialized_rows = uninitialized_vector<NormalizedKeyRow>(input_table->row_count());

  // Create list of chunks to materialize. The vector holds one extra sentinel entry (the total row count) so that
  // the rows of chunk i always span [chunk_offsets[i], chunk_offsets[i + 1]).
  auto total_offset = size_t{0};
  auto chunk_offsets = std::vector<size_t>(static_cast<size_t>(chunk_count) + 1);
  for (auto chunk_id = ChunkID{0}; chunk_id < chunk_count; ++chunk_id) {
    const auto chunk_size = input_table->get_chunk(chunk_id)->size();
    chunk_offsets[chunk_id] = total_offset;
    total_offset += chunk_size;
  }
  chunk_offsets[chunk_count] = total_offset;

  auto chunk_allocations = std::vector<uninitialized_vector<std::byte>>(chunk_count);
  auto materialization_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  materialization_tasks.reserve(chunk_count);
  for (auto chunk_id = ChunkID{0}; chunk_id < chunk_count; ++chunk_id) {
    materialization_tasks.emplace_back(std::make_shared<JobTask>([&, chunk_id]() {
      const auto chunk = input_table->get_chunk(chunk_id);
      const auto chunk_size = chunk->size();
      chunk_allocations[chunk_id] = uninitialized_vector<std::byte>(chunk_size * padded_key_size);

      auto* normalized_key_iter = materialized_rows.begin() + chunk_offsets[chunk_id];
      for (auto chunk_offset = ChunkOffset{0}; chunk_offset < chunk_size; ++chunk_offset) {
        const auto row_id = RowID{chunk_id, chunk_offset};
        *normalized_key_iter++ =
            NormalizedKeyRow(chunk_allocations[chunk_id].data() + (chunk_offset * padded_key_size), row_id);
      }

      normalized_key_iter = materialized_rows.begin() + chunk_offsets[chunk_id];
      auto key_offset = size_t{0};
      for (auto index = size_t{0}; index < search_column_count; ++index) {
        const auto sort_mode = _sort_definitions[index].sort_mode;
        const auto column_id = _sort_definitions[index].column;
        const auto column_data_type = input_table->column_data_type(column_id);
        const auto segment = chunk->get_segment(column_id);
        const auto ascending = sort_mode == SortMode::AscendingNullsFirst || sort_mode == SortMode::AscendingNullsLast;
        const auto nulls_first =
            sort_mode == SortMode::AscendingNullsFirst || sort_mode == SortMode::DescendingNullsFirst;
        resolve_data_type(column_data_type, [&](auto type) {
          using ColumnDataType = typename decltype(type)::type;
          materialize_segment_as_normalized_keys<ColumnDataType>(*segment, key_offset, ascending, column_stats[index],
                                                                 nulls_first, normalized_key_iter);
        });
        key_offset += column_stats[index].width();
      }

      // Fill the inline prefix now that all key bytes for this chunk exist.
      normalized_key_iter = materialized_rows.begin() + chunk_offsets[chunk_id];
      for (auto chunk_offset = ChunkOffset{0}; chunk_offset < chunk_size; ++chunk_offset, ++normalized_key_iter) {
        normalized_key_iter->prefix = load_key_prefix(normalized_key_iter->key_head, normalized_key_size);
      }

    }));
  }
  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(materialization_tasks);

  const auto key_materialization_time = timer.lap();

  // Run generation (sink phase): one sorted run per active worker, as DuckDB generates one thread-local sorted run per
  // thread. Materialization above is still chunk-parallel; the materialized row array is contiguous across chunks, so
  // a run is simply the worker's contiguous slice [run_offsets[r], run_offsets[r + 1]) and need not align with chunk
  // boundaries (each row carries its own key pointer). With a single worker (e.g., no NodeQueueScheduler), there is
  // exactly one run and the merge degenerates to extracting the RowIDs.
  const auto row_count = materialized_rows.size();
  const auto worker_count = determine_worker_count(row_count);
  const auto run_count = worker_count;
  auto run_offsets = std::vector<size_t>(run_count + 1);
  for (auto run_index = size_t{0}; run_index <= run_count; ++run_index) {
    run_offsets[run_index] = row_count * run_index / run_count;
  }

  // Scratch buffer for run generation, only needed by the out-of-place radix sort. Pdqsort, ska sort, and vergesort
  // (std::inplace_merge, which allocates its own buffer) do not use it.
  constexpr auto RUN_GENERATION_NEEDS_SCRATCH =
      RUN_GENERATION == RunGenerationAlgorithm::Radix ||
      (RUN_GENERATION == RunGenerationAlgorithm::Vergesort && VERGESORT_FALLBACK == VergesortFallback::Radix);
  auto sort_scratch = uninitialized_vector<NormalizedKeyRow>(RUN_GENERATION_NEEDS_SCRATCH ? row_count : size_t{0});

  // Sort each worker's slice independently and in parallel, one task per run. The algorithm is selected via
  // RUN_GENERATION.
  auto sort_run_tasks = std::vector<std::shared_ptr<AbstractTask>>();
  sort_run_tasks.reserve(run_count);
  for (auto run_index = size_t{0}; run_index < run_count; ++run_index) {
    sort_run_tasks.emplace_back(std::make_shared<JobTask>([&, run_index]() {
      auto* run_begin = materialized_rows.data() + run_offsets[run_index];
      auto* run_end = materialized_rows.data() + run_offsets[run_index + 1];
      auto* run_scratch = sort_scratch.data() + (RUN_GENERATION_NEEDS_SCRATCH ? run_offsets[run_index] : size_t{0});
      if constexpr (RUN_GENERATION == RunGenerationAlgorithm::Radix) {
        radix_sort(run_begin, run_end, run_scratch, normalized_key_size);
      } else if constexpr (RUN_GENERATION == RunGenerationAlgorithm::Vergesort) {
        const auto fallback = [&](NormalizedKeyRow* begin, NormalizedKeyRow* end) {
          if constexpr (VERGESORT_FALLBACK == VergesortFallback::SkaSort) {
            ska_sort(begin, end, normalized_key_size);
          } else {
            radix_sort(begin, end, run_scratch + (begin - run_begin), normalized_key_size);
          }
        };
        vergesort(run_begin, run_end, normalized_key_size, fallback);
      } else {
        boost::sort::pdqsort(run_begin, run_end,
                             [normalized_key_size](const NormalizedKeyRow& lhs, const NormalizedKeyRow& rhs) {
                               return lhs.less_than(rhs, normalized_key_size);
                             });
      }
    }));
  }
  Hyrise::get().scheduler()->schedule_and_wait_for_tasks(sort_run_tasks);

  const auto sort_time = timer.lap();

  // Merge the k sorted runs (k = worker count) into the final position list.
  auto runs = std::vector<std::pair<const NormalizedKeyRow*, const NormalizedKeyRow*>>();
  runs.reserve(run_count);
  for (auto run_index = size_t{0}; run_index < run_count; ++run_index) {
    runs.emplace_back(materialized_rows.data() + run_offsets[run_index],
                      materialized_rows.data() + run_offsets[run_index + 1]);
  }

  // Merge path: partitions per MERGE_PARTITIONING, computed as its own phase so that the cost of finding the
  // boundaries is reported separately from the cost of merging.
  const auto merge_partition_offsets = compute_merge_partition_offsets(row_count, worker_count);
  const auto merge_path_boundaries = compute_merge_path_boundaries(runs, normalized_key_size, merge_partition_offsets);

  const auto merge_path_time = timer.lap();

  auto position_list =
      merge_partitions(runs, normalized_key_size, row_count, merge_partition_offsets, merge_path_boundaries);

  const auto merge_time = timer.lap();

  // Steps: KeyMaterialization covers the column scan that fixes the key layout (widths, nullability, long strings) and
  // the encoding of the normalized keys into the row array, Sort the parallel run generation, MergePath the
  // computation of the merge-path partition boundaries, and MergeTime the merge itself (which also writes the position
  // list). ResultMaterialization is set below.
  auto& step_performance_data = dynamic_cast<OperatorPerformanceData<OperatorSteps>&>(*performance_data);
  step_performance_data.set_step_runtime(OperatorSteps::KeyMaterialization, key_materialization_time);
  step_performance_data.set_step_runtime(OperatorSteps::Sort, sort_time);
  step_performance_data.set_step_runtime(OperatorSteps::MergePath, merge_path_time);
  step_performance_data.set_step_runtime(OperatorSteps::MergeTime, merge_time);

  // W1 experiment (see free_sort_buffers_before_write_out): release the sort's buffers before the output is written.
  // The release is excluded from WRITE_OUT_US (the lap below is discarded); it only shows up in TOTAL_US.
  if (free_sort_buffers_before_write_out()) {
    { [[maybe_unused]] auto discarded = std::move(materialized_rows); }
    { [[maybe_unused]] auto discarded = std::move(sort_scratch); }
    { [[maybe_unused]] auto discarded = std::move(chunk_allocations); }
#if defined(__GLIBC__)
    malloc_trim(0);  // Hand the freed (possibly heap-resident) memory back to the OS.
#endif
    timer.lap();
  }

  // We have to materialize the output (i.e., write ValueSegments) if
  //  (a) it is requested by the user,
  //  (b) a column in the table references multiple tables (see write_reference_output_table for details), or
  //  (c) a column in the table references multiple columns in the same table (which is an unlikely edge case).
  // Cases (b) and (c) can only occur if there is more than one ReferenceSegment in an input chunk.
  auto must_materialize = _force_materialization == ForceMaterialization::Yes;
  const auto input_chunk_count = input_table->chunk_count();
  if (!must_materialize && input_table->type() == TableType::References && input_chunk_count > 1) {
    const auto input_column_count = input_table->column_count();

    for (auto input_column_id = ColumnID{0}; input_column_id < input_column_count; ++input_column_id) {
      const auto& first_segment = input_table->get_chunk(ChunkID{0})->get_segment(input_column_id);
      const auto& first_reference_segment = static_cast<ReferenceSegment&>(*first_segment);

      const auto& common_referenced_table = first_reference_segment.referenced_table();
      const auto& common_referenced_column_id = first_reference_segment.referenced_column_id();

      for (auto input_chunk_id = ChunkID{1}; input_chunk_id < input_chunk_count; ++input_chunk_id) {
        const auto& segment = input_table->get_chunk(input_chunk_id)->get_segment(input_column_id);
        const auto& referenced_table = static_cast<ReferenceSegment&>(*segment).referenced_table();
        const auto& referenced_column_id = static_cast<ReferenceSegment&>(*segment).referenced_column_id();

        if (common_referenced_table != referenced_table || common_referenced_column_id != referenced_column_id) {
          must_materialize = true;
          break;
        }
      }
      if (must_materialize) {
        break;
      }
    }
  }

  if (must_materialize) {
    sorted_table = write_materialized_output_table(input_table, std::move(position_list), _output_chunk_size);
  } else {
    sorted_table = write_reference_output_table(input_table, std::move(position_list), _output_chunk_size);
  }

  const auto& final_sort_definition = _sort_definitions[0];
  // Set the sorted_by attribute of the output's chunks according to the most significant sort operation, which is the
  // column the table was sorted by last.
  const auto output_chunk_count = sorted_table->chunk_count();
  for (auto output_chunk_id = ChunkID{0}; output_chunk_id < output_chunk_count; ++output_chunk_id) {
    const auto& output_chunk = sorted_table->get_chunk(output_chunk_id);
    output_chunk->set_immutable();
    output_chunk->set_individually_sorted_by(final_sort_definition);
  }

  step_performance_data.set_step_runtime(OperatorSteps::ResultMaterialization, timer.lap());
  return sorted_table;
}

}  // namespace hyrise
