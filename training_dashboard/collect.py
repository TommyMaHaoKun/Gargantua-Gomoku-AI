"""Executed over SSH: read current training only; no torch loads or mutations."""
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path('/root/autodl-tmp/gargantua_multi_20260911')
JSON_CACHE = {}
EPOCH_CACHE = {}
MONITOR_CACHE = None
MONITOR_TIME = 0


def read(path, default=None):
    try:
        stat=path.stat();stamp=(stat.st_mtime_ns,stat.st_size)
        cached=JSON_CACHE.get(path)
        if cached and cached[0]==stamp:return cached[1]
        value=json.loads(path.read_text());JSON_CACHE[path]=(stamp,value)
        return value
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def tail(path, size=24000):
    try:
        with path.open('rb') as f:
            f.seek(max(0, path.stat().st_size-size))
            return f.read().decode('utf-8', errors='replace')
    except FileNotFoundError:
        return ''


def cpu_quota(cgroup=Path('/sys/fs/cgroup')):
    allowed=len(os.sched_getaffinity(0))
    try:
        quota,period=(cgroup/'cpu.max').read_text().split()
        if quota != 'max':return min(allowed,float(quota)/float(period))
    except (FileNotFoundError,ValueError,ZeroDivisionError):pass
    try:
        quota=float((cgroup/'cpu/cpu.cfs_quota_us').read_text())
        period=float((cgroup/'cpu/cpu.cfs_period_us').read_text())
        if quota>0:return min(allowed,quota/period)
    except (FileNotFoundError,ValueError,ZeroDivisionError):pass
    return allowed


def snapshot():
    global MONITOR_CACHE,MONITOR_TIME
    sys.path.insert(0, str(ROOT))
    import monitor_zero
    # Full historical bottleneck audit stays at 15 s; live state/resources sample at 1 s.
    if MONITOR_CACHE is None or time.monotonic()-MONITOR_TIME>=15:
        MONITOR_CACHE=monitor_zero.inspect();MONITOR_TIME=time.monotonic()
    monitor=MONITOR_CACHE
    state = read(ROOT/'status.json')
    if not state:
        raise RuntimeError('Training status unavailable')
    now = time.time()
    generation = state['generation']
    mix = read(ROOT/'training_mix.json', {})
    effective = mix.get('effective_generation', 119)
    records = [read(p) for p in sorted((ROOT/'generations').glob('g*/COMPLETE.json'))]
    records = [x for x in records if x]
    history = []
    for x in records:
        a = x['audit']; v = x['validation']
        history.append({'generation':x['generation'], 'time':x['finished_at'],
            'samples':x['training_samples'], 'vloss':v['vloss'], 'p0loss':v['p0loss'],
            'pacc1':v['pacc1'], 'games':a['verified_games'], 'new_positions':a['new_unique_positions'].get('train',0),
            'nn_rows_per_second':x.get('nn_rows_per_second'),
            'only19':a['generation'] >= effective})
    recent = records[-16:]
    seconds_per_round = ((recent[-1]['finished_at']-recent[0]['finished_at'])/(len(recent)-1)) if len(recent)>1 else None
    arenas = []
    for p in sorted((ROOT/'arenas').glob('g*/result.json')):
        a = read(p)
        if not a: continue
        arenas.append({'generation':int(p.parent.name[1:]), 'champion':Path(a['champion']).parent.name,
            'score':a['score'], 'ci':a['ci95_pair_bootstrap'], 'games':a['games'],
            'black':a['candidate_black_score'], 'white':a['candidate_white_score'],
            'promoted':bool(a['internal_promote']), 'boards':a.get('evaluation_board_sizes', [13,15,19,20])})
    work = ROOT/'generations'/f'g{generation:06d}'
    phase = state['phase']
    progress = {'label':'当前阶段', 'done':None, 'total':None}
    if phase == 'selfplay':
        # Started games are not completed games. Use fully written SGF records only.
        completed = 0
        attempts = sorted((work/'selfplay').glob('attempt*'))
        if attempts:
            for p in attempts[-1].rglob('*.sgfs'):
                with p.open('rb') as f:
                    completed += sum(1 for line in f if line.rstrip().endswith(b')'))
        progress = {'label':'已写入完整棋谱（采集目标）', 'done':completed, 'total':512}
    elif phase == 'training':
        plan = read(work/'TRAIN_PLAN.json', {})
        metric = None
        for line in reversed(tail(ROOT/'train/metrics_train.json').splitlines()):
            try: metric=json.loads(line);break
            except json.JSONDecodeError: continue
        start = plan.get('start_samples', 0)
        current = max(state.get('training_samples',0), (metric or {}).get('nsamp',0))
        progress = {'label':'当前短 epoch 样本（日志已记录）',
            'done':max(0,min(plan.get('samples',0),current-start)), 'total':plan.get('samples')}
    elif phase == 'arena':
        path=ROOT/'arenas'/f'g{generation+1:06d}'/'games.jsonl'
        completed=0
        if path.exists():
            for line in path.read_text().splitlines():
                try: json.loads(line);completed+=1
                except json.JSONDecodeError: pass
        progress={'label':'评测已完成对局','done':completed,'total':512}
    checkpoint=ROOT/'train/checkpoint.ckpt'
    gpu=None
    try:
        output=subprocess.check_output(['nvidia-smi',
            '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
            '--format=csv,noheader,nounits'],text=True,timeout=4)
        row=next(csv.reader(io.StringIO(output)))
        def number(s):
            try:return float(s.strip())
            except ValueError:return None
        gpu=dict(zip(['name','utilization','memory_used','memory_total','temperature','power'],
            [row[0].strip()]+[number(v) for v in row[1:]]))
    except (OSError,subprocess.SubprocessError,StopIteration): pass
    disk=shutil.disk_usage(ROOT)
    experiment=read(ROOT/'distillation/rapfi_value_20260912/diagnostic_status.json',{}) or read(ROOT/'distillation/rapfi_value_20260912/trial_status.json',{}) or read(ROOT/'distillation/rapfi_value_20260912/status.json',{}) or read(ROOT/'distillation/rapfi_deep_20260912/trial_status.json',{}) or read(ROOT/'distillation/rapfi_deep_20260912/status.json',{}) or read(ROOT/'distillation/rapfi_policy_20260912/trial_status.json',{})
    search_trial=read(ROOT/'transitions/search_quality_20260912/plan.json',{})
    if search_trial:
        experiment=dict(search_trial,phase='search_quality_'+search_trial.get('phase','unknown'),method='400 visits selfplay quality experiment')
    joint=read(ROOT/'distillation/rapfi_joint_20260912/trial_status.json',{})
    if joint: experiment=joint
    fresh=read(ROOT/'transitions/fresh_generator_20260912/plan.json',{})
    if fresh: experiment=dict(fresh,phase='fresh_generator_window',method='G231 selfplay and 100k recent replay')
    averaged=read(ROOT/'distillation/swa_review_20260912/status.json',{})
    if averaged and averaged.get('phase')!='waiting_window_completion': experiment=averaged
    lr_trial=read(ROOT/'distillation/lr_control_20260912/status.json',{})
    if lr_trial: experiment=lr_trial
    full_teacher=read(ROOT/'distillation/full_teacher_20260912/trial_status.json',{})
    if full_teacher: experiment=full_teacher
    policy_review=read(ROOT/'distillation/full_teacher_20260912/policy_arena_review/status.json',{})
    if policy_review.get('phase')=='policy_control_arena': experiment=policy_review
    strategic=read(ROOT/'distillation/strategic_teacher_20260912/trial_status.json',{})
    if strategic: experiment=strategic
    qualification=read(ROOT/'distillation/teacher_strength_extended_deep/status.json',{}) or read(ROOT/'distillation/teacher_strength_extended_fast/status.json',{})
    if qualification: experiment=qualification
    latest_generator=read(ROOT/'transitions/latest_generator_20260912/plan.json',{})
    if latest_generator: experiment=dict(latest_generator,phase='latest_generator_window',method='最新学生生成19路自对弈；45分钟或16批预算')
    replay_control=read(ROOT/'distillation/replay_control_20260912/status.json',{})
    if replay_control: experiment=replay_control
    replay_dose=read(ROOT/'distillation/replay_dose_20260912/status.json',{})
    if replay_dose: experiment=replay_dose
    early_teacher=read(ROOT/'distillation/early_teacher_20260912/status.json',{})
    if early_teacher: experiment=early_teacher
    early_full=read(ROOT/'distillation/early_full_teacher_20260912/trial_status.json',{}) or read(ROOT/'distillation/early_full_teacher_20260912/chain_status.json',{})
    if early_full: experiment=early_full
    early_policy=read(ROOT/'distillation/early_full_teacher_20260912/policy_arena_review/status.json',{})
    if early_policy: experiment=early_policy
    head_only=read(ROOT/'distillation/policy_head_20260912/trial_status.json',{})
    if head_only: experiment=head_only
    current_teacher=read(ROOT/'distillation/current_teacher_20260912/status.json',{})
    if current_teacher: experiment=current_teacher
    current_full=read(ROOT/'distillation/current_full_teacher_20260912/trial_status.json',{}) or read(ROOT/'distillation/current_full_teacher_20260912/chain_status.json',{})
    if current_full: experiment=current_full
    current_policy=read(ROOT/'distillation/current_full_teacher_20260912/policy_arena_review/status.json',{})
    if current_policy: experiment=current_policy
    search_dependency=read(ROOT/'distillation/search_dependency_20260912/status.json',{})
    if search_dependency: experiment=search_dependency
    database=read(ROOT/'distillation/database_games_20260912/controller.json',{})
    if database:
        experiment=database
        trial=read(ROOT/'distillation/database_games_20260912/dataset/trial_status.json',{})
        if database.get('phase')=='database_training' and trial: experiment=trial
        phase=experiment.get('phase','database_teacher_reanalysis')
        progress={'label':'棋谱专项：已处理对局' if phase=='database_teacher_reanalysis' else '棋谱专项：训练样本',
                  'done':experiment.get('samples_completed',experiment.get('completed')),
                  'total':experiment.get('samples_target',experiment.get('total'))}
        state={**state,'phase':phase,'pid':database.get('pid'),'updated_at':experiment.get('updated_at'),
               'phase_started':experiment.get('started_at'),
               'budget_deadline':database.get('training_deadline',database.get('preparation_deadline'))}
    tactics=read(ROOT/'distillation/tactical_course_20260912/status.json',{})
    if tactics:
        experiment=tactics
        phase=tactics.get('phase','tactical_classification')
        progress={'label':'战术专项：已处理','done':tactics.get('completed'),'total':tactics.get('total')}
        state={**state,'phase':phase,'pid':tactics.get('pid'),'updated_at':tactics.get('updated_at'),
               'phase_started':tactics.get('started_at'),
               'budget_deadline':tactics.get('active_deadline',tactics.get('training_deadline',tactics.get('proof_deadline',tactics.get('preparation_deadline'))))}
    defense=read(ROOT/'defense_stage_a_20260912/status.json',{})
    if defense:
        experiment=defense
        phase=defense.get('phase','stage_a1_balanced_openings')
        progress={'label':'主循环修复：阶段进度' if phase.startswith('repair_') else '防守专项：已完成','done':defense.get('completed'),'total':defense.get('total')}
        state={**state,'phase':phase,'pid':defense.get('pid'),'updated_at':defense.get('updated_at'),
               'phase_started':defense.get('started_at'),'budget_deadline':defense.get('active_deadline')}
    experiment={k:experiment[k] for k in ('phase','method','baseline','arm','epoch','samples_completed','samples_target','completed','total','started_at','updated_at','reason','error','categories','classified_positions','candidates_completed','accepted_by_next_player','rejected','inflight','stage') if k in experiment}
    alerts=list(monitor['alerts'])
    if defense:
        alerts=[]
        if 'needs_intervention' in phase:alerts.append(defense.get('error',phase))
    if phase in ('needs_intervention','budget_review_required'):
        alerts.append(state.get('error',phase))
    if disk.free < 4*1024**3:alerts.append('Disk below 4 GiB')
    short_epochs=0
    for p in (ROOT/'generations').glob('g*/train.log'):
        stat=p.stat();stamp=(stat.st_mtime_ns,stat.st_size)
        if p not in EPOCH_CACHE or EPOCH_CACHE[p][0]!=stamp:
            EPOCH_CACHE[p]=(stamp,p.read_text(errors='replace').count('Hit max epochs this instance, done'))
        short_epochs+=EPOCH_CACHE[p][1]
    return {'observed_at':now,'phase':phase,'phase_started':state.get('phase_started'),
        'phase_progress':progress, 'alive':bool(state.get('pid') and Path('/proc/'+str(state['pid'])).exists()), 'generation':generation,
        'short_epochs':short_epochs,'only19_rounds':sum(x['only19'] for x in history),
        'training_samples':state.get('training_samples'), 'samples_label':'已完成轮次累计样本',
        'games':state.get('cumulative_games'),'positions':state.get('cumulative_rows'),
        'unique_train':records[-1]['audit']['total_unique_positions'].get('train') if records else None,
        'champion':state.get('champion'),'started_at':state['started_at'],
        'budget_deadline':state.get('budget_deadline'),'last_promotion_at':state.get('last_promotion_at'),
        'review_deadline':state.get('last_promotion_at',state['started_at'])+21600,
        'seconds_per_round':seconds_per_round,'history':history,'arenas':arenas,'alerts':alerts,
        'reviews_due':monitor['reviews_due_hours'],'checkpoint_at':checkpoint.stat().st_mtime if checkpoint.exists() else None,
        'disk':{'free':disk.free,'total':disk.total},'gpu':gpu,
        'cpu_quota':cpu_quota(),
        'training_boards':[int(k) for k,v in mix.get('weights',{'19':1}).items() if v],
        'log_changed_at':state.get('log_last_change'),'status_updated_at':state.get('updated_at'),
        'test_evaluated':False,'public_strength_proven':False,'experiment':experiment}


if __name__=='__main__':
    if '--stream' in sys.argv:
        while True:
            started=time.monotonic()
            try:
                value=snapshot()
            except Exception:
                value={'collector_error':True}
            try:
                print(json.dumps(value,allow_nan=False),flush=True)
            except (BrokenPipeError,OSError):break
            time.sleep(max(0,1-(time.monotonic()-started)))
    else:print(json.dumps(snapshot(),allow_nan=False))
