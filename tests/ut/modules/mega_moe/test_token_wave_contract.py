"""Verify the MXFP8 wave descriptor and the device's variable-row partition rules."""
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from hyper_multicore.experimental import MegaMoeSchedulerOptions, MegaMoeTuningOptions
from hyper_multicore.modules.mega_moe.backends.mxfp8.diagnostics import _capture_token_wave_annotation
from hyper_multicore.modules.mega_moe.backends.mxfp8.graph import build_mxfp8_runtime
from hyper_multicore.modules.mega_moe.backends.mxfp8.token_wave import (
    serialize_token_wave_plan, token_wave_profile_records, token_wave_storage_bytes, validate_token_wave_device,
)
from hyper_multicore.modules.mega_moe.schedule import explain_schedule, resolve_compute_split
from hyper_multicore.modules.mega_moe.spec import MegaMoeSpec
from hyper_multicore.scheduler.config import TaskType
from tests.common.native_sources import native_source


def test_token_wave_descriptor_and_partition(tmp_path):
    header = native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_token_wave.h'), tmp_path)
    native_source(Path('hyper_multicore/ops/common/mega_moe/contracts/mx_launch_descriptor.h'), tmp_path)
    source = tmp_path / 'contract.cpp'
    source.write_text('''
#include <fstream>
#include "mx_launch_descriptor.h"
#include "mx_token_wave.h"

using namespace MulticoreMx;
constexpr bool CheckOutOfOrderIssuance() {
  WaveReadyCursor cursor{};
  cursor.Mark(31);
  cursor.Mark(2);
  cursor.Advance();
  if (cursor.head != 0 || !cursor.IsIssued(2) || !cursor.IsIssued(31)) return false;
  cursor.Mark(0);
  cursor.Advance();
  if (cursor.head != 1 || !cursor.IsIssued(1) || !cursor.IsIssued(30)) return false;
  cursor.Mark(0);
  cursor.Advance();
  return cursor.head == 3 && !cursor.IsIssued(0) && cursor.IsIssued(28);
}
static_assert(CheckOutOfOrderIssuance());

static_assert(ReadyBitmapWords(0) == 0 && ReadyBitmapWords(32) == 1 && ReadyBitmapWords(33) == 2);
static_assert(ReadyBitmapWindow(0x80000000, 1, 31, 24) == 3);
static_assert(ReadyBitmapWindow(0, 0xffffffff, 31, 1) == 0);
static_assert(ReadyBitmapWindow(0xffffffff, 0xffffffff, 8, 24) == 0xffffff);
constexpr auto storage = WaveStorage(307, 7, 32);
static_assert(storage.words - storage.ready_bitmaps == 20);

struct Operand { uint32_t input_position; };
struct TestTask { uint32_t num_inputs, num_outputs; Operand inputs[4], outputs[4]; };
constexpr TestTask valid{1, 1, {{3}}, {{0}}};
constexpr TestTask bad_input{1, 1, {{4}}, {{0}}};
constexpr TestTask bad_output{1, 1, {{0}}, {{4}}};
constexpr TestTask bad_count{5, 1, {{0}}, {{0}}};
static_assert(AreMxTaskOperandsValid(valid, 4));
static_assert(!AreMxTaskOperandsValid(bad_input, 4));
static_assert(!AreMxTaskOperandsValid(bad_output, 4));
static_assert(!AreMxTaskOperandsValid(bad_count, 4));
constexpr TokenWavePlan unsupported{MX_TOKEN_WAVE_MAGIC, MX_TOKEN_WAVE_VERSION, 768, 256};
static_assert(!IsTokenWavePlanValid(unsupported));

int main(int, char **argv) {
  TokenWavePlan plan{};
  std::ifstream descriptor(argv[1], std::ios::binary);
  if (!descriptor.read(reinterpret_cast<char *>(&plan), sizeof(plan))) return 1;
  if (!IsTokenWavePlanValid(plan) || plan.compute_rows != 512 || plan.tile_capacity != 307) return 2;
  if (plan.quant_task == 0 ||
      plan.dw2_task <= plan.quant_task || plan.first_gmm_task <= plan.dw2_task ||
      plan.activation_task <= plan.first_gmm_task || plan.dw1_task <= plan.activation_task ||
      plan.last_gmm_task <= plan.dw1_task) return 3;
  if (sizeof(uint32_t) * WaveStorage(plan.tile_capacity, 7, 32).words != std::stoul(argv[2])) return 4;

  // The expert starts at 11. The peer starts 480 rows inside it, so its
  // first GET overlaps two compute tiles and its final PUT is short.
  constexpr RowRange expert{11, 661};
  constexpr RowRange peer{491, 650};
  constexpr auto get = RowPartition(peer, 128, 0);
  constexpr auto put_tail = RowPartition(peer, 128, 1);
  constexpr auto cross = IntersectingPartitions(expert, 512, get);
  constexpr auto last = IntersectingPartitions(expert, 512, put_tail);
  constexpr auto ready = IntersectingPartitions(peer, 128, RowPartition(expert, 512, 1));
  static_assert(get.begin == 491 && get.end == 619);
  static_assert(put_tail.begin == 619 && put_tail.end == 650);
  static_assert(cross.begin == 0 && cross.end == 2);
  static_assert(IntersectingRows(get, RowPartition(expert, 512, 0)) == 32);
  static_assert(IntersectingRows(get, RowPartition(expert, 512, 1)) == 96);
  static_assert(last.begin == 1 && last.end == 2);
  static_assert(ready.begin == 0 && ready.end == 2);
  static_assert(RowPartition(expert, 512, 1).end == 661);
  static_assert(IntersectingPartitions(expert, 512, RowPartition(peer, 128, 2)).end == 0);

  constexpr auto first = ExpertTileIds({0, 153600}, 512, 0);
  constexpr auto empty = ExpertTileIds({153600, 153600}, 512, first.end);
  constexpr auto next = ExpertTileIds({153600, 153601}, 512, empty.end);
  static_assert(first.begin == 0 && first.end == 300);
  static_assert(empty.begin == 300 && empty.end == 300);
  static_assert(next.begin == 300 && next.end == 301);
  static_assert(WaveHeader(0, 1) == 1);
  static_assert(WaveHeader(1, 3) == 7);
  static_assert(WaveHeader(0, UINT32_MAX) == UINT32_MAX);
  constexpr WavePacket wave{3, {0, 254, 17}, 3};
  constexpr auto packet = UnpackWave(PackedWave(wave));
  static_assert(packet.stage == 3 && packet.size == 3);
  static_assert(packet.groups[0] == 0 && packet.groups[1] == 254 && packet.groups[2] == 17);
  static_assert(PackedWave({0, {0, 255}, 2}) == 0);
  static_assert(WaveColumn(0, 1, 24, 32) == 0);
  static_assert(WaveColumn(0, 2, 24, 32) == 16);
  static_assert(WaveColumn(21, 2, 24, 32) == 13);
}
''', encoding='utf-8')
    descriptor = tmp_path / 'plan.bin'
    spec = MegaMoeSpec(
        local_num_tokens=3584, hidden_size=7168, intermediate_size=3072, num_experts=56, top_k=6,
        initial_capacity_factor=None, receive_capacity=153607, ep_size=8, ep_group=None, rank_id=0,
        num_cube_cores=32, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', schedule_policy='token_wave', compute_split=512,
    )
    runtime = build_mxfp8_runtime(spec, forward=False)
    assert runtime.config.all_event_num_triggers[runtime.config.completion_event] == 2 * spec.num_cube_cores
    narrow = build_mxfp8_runtime(replace(spec, compute_split=256), forward=False)
    wide_schedule, narrow_schedule = explain_schedule(runtime.config), explain_schedule(narrow.config)
    assert wide_schedule['schedule']['compute_split'] == 512
    assert wide_schedule['plan_sha256'] != narrow_schedule['plan_sha256']
    assert wide_schedule['runtime_sha256'] == narrow_schedule['runtime_sha256']
    stages = wide_schedule['schedule']['template_stages']
    assert stages['dw_down'][0] not in wide_schedule['tasks']
    assert all(queue['kind'] == 'aiv' and queue['worker'] % 2 for queue in wide_schedule['queues'])
    pulls = [task for task in wide_schedule['tasks'].values() if task['type'] == TaskType.TASK_SHMEM_GET_MEM]
    puts = [task for task in wide_schedule['tasks'].values() if task['type'] == TaskType.TASK_SHMEM_PUT_MEM_SIGNAL]
    assert pulls and all(task['completion'] == 'tile_rows' and 'trigger_event' not in task for task in pulls)
    assert puts and all(task['readiness'] == 'last_gmm_tiles' and 'dependent_event' not in task for task in puts)
    plan = runtime.wave_descriptor
    descriptor.write_bytes(plan)
    assert token_wave_profile_records(plan, spec.local_experts) == {
        'wave': (628, 1228), 'task': (1870, 2149),
    }
    binary = tmp_path / 'contract'
    subprocess.run(['g++', '-std=c++17', '-I', str(header.parent), str(source), '-o', str(binary)], check=True)
    subprocess.run([str(binary), str(descriptor),
                    str(token_wave_storage_bytes(plan, spec.local_experts, spec.num_cube_cores))], check=True)


def test_token_wave_builds_ep64_queues_with_shared_aiv_owners(monkeypatch):
    monkeypatch.setenv('HYPER_MULTICORE_MX_GMM_TILE', 'baseline')
    scheduler = MegaMoeSchedulerOptions(policy='token_wave')
    tuning = MegaMoeTuningOptions(dispatch_mode='pull', dispatch_split=256, scheduler=scheduler)
    spec = MegaMoeSpec(
        local_num_tokens=512, hidden_size=6144, intermediate_size=2048, num_experts=64 * 7, top_k=8,
        initial_capacity_factor=None, receive_capacity=8192, ep_size=64, ep_group=None, rank_id=63,
        num_cube_cores=24, architecture=3510, precision='mxfp8', dispatch_mode='pull',
        transport_engine='udma', udma_dual_qp=True, pair_peer_puts=True,
        schedule_policy=scheduler.policy, compute_split=resolve_compute_split(tuning, scheduler, 'mxfp8'),
        dispatch_split=tuning.dispatch_split,
    )
    validate_token_wave_device(spec)
    fragments_per_peer = spec.local_experts * (spec.local_num_tokens // spec.dispatch_split)
    for forward in (True, False):
        runtime = build_mxfp8_runtime(spec, forward=forward)
        cfg = runtime.config
        plan = explain_schedule(cfg)
        assert len(plan['queues']) == spec.num_cube_cores
        owners = {}
        for queue in plan['queues']:
            for task_id in queue['tasks']:
                task = cfg.all_tasks[task_id]
                if task.task_type == TaskType.TASK_SHMEM_GET_MEM:
                    peer = task.task_index // fragments_per_peer
                    if peer != spec.rank_id:
                        assert owners.setdefault(peer, queue['worker']) == queue['worker']
        assert owners.keys() == set(range(spec.rank_id))
        assert len(set(owners.values())) == spec.num_cube_cores


@pytest.mark.parametrize(('split', 'direction', 'first', 'last', 'quant'), [
    (256, 'forward', 'Up', 'Down', 'QuantX'),
    (512, 'backward', 'Da', 'Dx', 'QuantDy'),
])
def test_detailed_trace_links_tiles_across_task_and_wave(split, direction, first, last, quant):
    """Match exact Wave membership and a transfer spanning two Tiles after an empty expert."""
    expert_count = 2
    spec = SimpleNamespace(local_experts=expert_count, rank_id=2, local_num_tokens=1024, num_cube_cores=32,
                           hidden_size=64, compute_split=split)
    descriptor = serialize_token_wave_plan(receive_capacity=split + 80, local_experts=expert_count,
                                           compute_split=split, stage_tasks=(0, 1, 2, 3))
    capacity = struct.unpack('<12I', descriptor)[4]
    scratch = bytearray(token_wave_storage_bytes(descriptor, expert_count, 32))
    packet_words = (0, 0, 0, 0x80000201, 1, 2, 0, 6)
    if direction == 'backward':
        packet_words += (2, 0, 0, 9)
    packet_words += (0, 0, 0, 0xFFFFFFFF)
    struct.pack_into(f'<{len(packet_words)}I', scratch, 4 * (1 + expert_count + capacity * 5), *packet_words)
    group_list = torch.tensor([0, split + 80])
    offsets = torch.tensor([0, (split - 32) * spec.hidden_size])
    sizes = torch.tensor([0, 64 * spec.hidden_size])
    routes = {stage: (offsets, sizes, 128) for stage in ('Dispatch', 'Combine')}

    def event(name, stage, **args):
        return {'ph': 'X', 'name': name, 'args': {'task_stage': stage, **args}}

    for wave in (False, True):
        entries = [event('Expert5_Dispatch_task9', 'Dispatch', stage_task_index=8),
                   event(f'Expert5_{quant}_task1', quant, stage_task_index=0, task_id=1),
                   event('Expert5_Combine_task9', 'Combine', stage_task_index=8)]
        if wave:
            entries.extend([
                event(f'{first} wave', first, wave_id=0),
                event(f'{first} FIX', first, tile_id=1, end_kind='fix_observed'),
                event(f'{last} wave', last, wave_id=1),
            ])
            expected = [f'{first}_wave0_tile_0_tile_1', f'{first}_wave0_FIX_task2_tile_1',
                        f'{last}_wave1_tile_0_tile_1']
            if direction == 'backward':
                entries.append(event('Dw2', 'Dw2', schedule_index=2, task_template_id=100, block_id=3))
                expected.append('Expert5_Dw2_task36')
        else:
            entries.append(event(f'Expert5_{first}_task2', first, tile_id=1, m_block_in_tile=split // 256 - 1))
            expected = [f'Expert5_{first}_task2_tile_1']
        annotate = _capture_token_wave_annotation(
            'wave' if wave else 'task', spec=spec, quant_stages=(quant,), wave_stages=(first, last),
            descriptor=descriptor, scratch=torch.frombuffer(scratch, dtype=torch.uint8),
            group_list=group_list, routes=routes, resolve_task_index=lambda task_id: 33,
        )
        short = [{**item, 'args': dict(item['args'])} for item in entries]
        annotate({'traceEvents': short, 'megaKernelCycleTrace': {'detailedTaskNames': False}})
        annotate({'traceEvents': entries, 'megaKernelCycleTrace': {'detailedTaskNames': True}})
        assert [item['args'] for item in short] == [item['args'] for item in entries]
        assert entries[1]['args']['stage_task_index'] == 33 and entries[1]['args']['tile_id'] == 0
        assert [item['name'] for item in entries] == [
            'Expert5_Dispatch_task9_tile_0_tile_1', f'Expert5_{quant}_task1_tile_0',
            'Expert5_Combine_task9_tile_0_tile_1', *expected,
        ]
        if wave:
            fix = entries[4]['args']
            assert (fix['wave_id'], fix['tile_ids']) == (0, [1])
            assert 'task_number' not in fix
            if direction == 'backward':
                dw = entries[-1]['args']
                assert (dw['task_id'], dw['owner_id'], dw['task_number']) == (135, 5, 36)
                assert 'wave_id' not in dw and 'tile_ids' not in dw
