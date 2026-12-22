"""Regenerate the stand-alone Chinese report from the copied experiment records."""
from analysis2 import *
import random
from audit import audit
audit_result=audit()
timeline=json.loads((src/'timeline.json').read_text(encoding='utf-8'))
txs=timeline['changes']
trace_totals=timeline['totals']
cpu=json.loads((src/'cpu_checks.json').read_text(encoding='utf-8'))
assert {r['test'] for r in cpu['checks']} >= {'stale_rejected','restore_intermediate','partial_activation','fence_after_commit_error','restored_after_restart'}
out=root.parent
start=1797888760
if (src/'deadline.txt').exists(): start=int((src/'deadline.txt').read_text())-7200
end=start+7200
finished=(src/'finished2.txt')
closed=dt.datetime.fromisoformat(finished.read_text().strip()).timestamp() if finished.exists() else None
def esc(s): return html.escape(str(s))
def csvfile(name,rows):
    with (src/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def with_local_time(items):
    return [dict(local_time=fmt(r['ts']),**r) for r in items]
csvfile('requests.csv',[{**timeline['requests'][r['id']],**r} for r in with_local_time(requests)])
csvfile('rounds.csv',[{**{k:l[k] for k in ('round_no','confirm_no','phase_round','switch_no','tx','eval_tx','eval_seq','first_request','last_request')},**r}
                      for l,r in zip(timeline['rounds'],with_local_time(rounds))])
csvfile('changes.csv',[dict(switch_no=t['switch_no'],tx=t['tx'],op=t['op'],**r)
                       for t,r in zip(txs,with_local_time(part('switch')))])
expl={
'A':'DP8 · 首次启动，Worker 缺少 acl。后续加载镜像自带 CANN 环境。',
'B':'DP8 / TP1 · 官方 FP8 配置适配 BS=1，4096 分块，通信量化模式 4。',
'C':'DP1 / TP8 · MXFP8 尺度尾部有 9 组，无法按两两配对重排。',
'D':'DP2 / TP4 · HCCL 连接未就绪，连续 4 分钟各卡利用率采样均为零，停止该进程组。',
'E':'DP1 / TP8 · 开启 FlashComm1，仍触发 9 组尺度重排错误。',
'F':'DP4 / TP2 · FlashComm1 与共享专家 DP，建链停在 1/2，停止该组。',
'G':'DP8 / TP1 · MegaMoE 共享专家融合，关闭独立共享专家多流重叠。',
'H':'DP1 / TP8 · 为缩放值补齐尾位。加载通过，SwiGLU 输入 576 不满足 128 对齐。',
'I':'DP1 / TP8 · 对齐门控、上投影与下投影。原生一致性检查发现重复补齐，K 为 352 与 320。',
'J':'DP1 / TP8 · 只在融合路径补齐。通过前述检查，稀疏 MLA 仅接受 64 个查询头，本地 8 头不支持。',
'K':'DP8 / TP1 · 文本模式、预填充上限 8192，通信量化随模型默认值。',
'L':'同 K，预填充上限增至 16640，覆盖最长的 16448 token 输入。',
'M':'同 L，强制 MC2 合并阶段的通信量化模式为 4。',
'N':'沿用 B 的引擎参数，仅把预填充上限从 4096 改为 16640。新增 4 种采样候选。'}
explain={
'R01':'索引选择替代高级索引','R02':'预填充贪心采样','R03':'草稿校验改为直接 argmax',
'R04':'两路径共用 argmax','R05':'索引选择与 max','R06':'连续视图与 argmax',
'R07':'连续视图、max 与首个失配','R08':'连续视图与 top1','R09':'128 词表分块','R10':'256 词表分块',
'R11':'512 分块，尾部补负无穷','R12':'索引选择与首个失配','R13':'连续视图，保留原生采样','R14':'索引选择与 top1',
'R15':'连续视图与缓存匹配位置','R16':'256 分块与缓存位置','R17':'累乘统计匹配前缀','R18':'128 分块与缓存位置'}
outputs=[]
def add(s):outputs.append(s)
def grid(headers,data):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in r)+'</tr>' for r in data)+'</tbody></table></div>'
def details(title,body):
    add('<details><summary>'+esc(title)+'</summary>'+body+'</details>')
def section(num,name):
    add(f'<h2 id="s{num}"><span>{num:02d}</span> {name}</h2>')
def p(s):add('<p>'+s+'</p>')
def note(s):add('<aside>'+s+'</aside>')
def fmtm(x):return f'{x:.3f}'
def ratio(x):return f'{x:.2f}×'
def pct(x):return f'{100*x:.1f}%'
def delta(x):return f'{100*x:+.2f}%'
def paired_gain(p):
    pairs=paired(p)
    if not pairs:return []
    rng=random.Random(222)
    def effect(xs):
        return 1-sum(t['tpot'] for a,t in xs)/sum(a['tpot'] for a,t in xs)
    limits=sorted(effect(rng.choices(pairs,k=len(pairs))) for i in range(5000))
    rate=sum(a['wall'] for a,t in pairs)/sum(t['wall'] for a,t in pairs)
    return [p,winner(p),len(pairs),delta(effect(pairs)),f'{delta(limits[124])} 至 {delta(limits[4874])}',delta(rate-1)]
def bs(rows):
    # Each complete four-request cycle is a sampling unit.
    vals=[metric(rows[j:j+4])['tpot'] for j in range(0,len(rows),4)]
    if len(vals)<2:return '—'
    rng=random.Random(222)
    means=sorted(st.mean(rng.choices(vals,k=len(vals))) for _ in range(1000))
    return f'{means[24]:.3f}–{means[974]:.3f}'
def summary(label,rows,b):
    m=metric(rows)
    return [label,len(rows)//4,fmtm(m['tpot']),bs(rows),f"{m['ttft']:.1f}",f"{m['tps']:.2f}",ratio(m['tps']/b['tps']),f"{m['card']:.4f}"]
def measures(q):
    m=metric(q)
    return f"{m['tpot']:.3f} ms/token，{m['tps']:.2f} token/s"
baseline=choose('B')
b=metric(baseline)
runs={}
for ph in phases:
    if choose(ph):runs[ph+' 原生采样']=choose(ph)
    m=winner(ph)
    if m and m!='stock' and choose(ph,m):
        runs[ph+' 热更']=choose(ph,m)
stable={k:v for k,v in runs.items() if len(v)>=20}
csvfile('results.csv',[dict(phase=k.split()[0],method=winner(k.split()[0]) if '热更' in k else 'stock',**metric(rows)) for k,rows in runs.items()])
best=min(stable,key=lambda k:metric(stable[k])['tpot'])
fast=max(stable,key=lambda k:metric(stable[k])['tps'])
z=runs[best]; v=metric(z)
speed=metric(runs[fast])
usage=read("usage.jsonl")
fields=['NPU Utilization(%)','Aicube Usage Rate(%)','Aivector Usage Rate(%)','HBM Bandwidth Usage Rate(%)']
use=[r for r in usage if all(f in r['fields'] for f in fields)]
def util(xs):
    return [len(xs)]+[f"{st.mean(r['fields'][f] for r in xs):.1f}%" if xs else '—' for f in fields]
add("""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepSeek V4.1-Flash · rsinner × vLLM-Ascend 八卡优化实录</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f7;color:#142d40;font:16px/1.76 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:auto;padding:28px 30px 60px}header{background:#102d40;color:white;padding:36px 40px;border-radius:20px}
h1{font-size:clamp(24px,3vw,38px);letter-spacing:-.7px;line-height:1.35;margin:12px 0}header p{margin:8px 0;color:#d4e5e9}
small,footer{font-size:14px;color:#516677}header small{color:#7eddd0;letter-spacing:1.8px}
nav{display:flex;flex-wrap:wrap;gap:12px 26px;padding:17px 4px}a{color:#076d71;text-underline-offset:4px}nav a{text-decoration:none;font-size:15px}
h2{font-size:24px;margin:42px 0 16px;line-height:1.48}h2 span{color:#078479;margin-right:8px;font-size:19px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:22px 0}.cards div{padding:18px 20px;border:1px solid #dfe7ea;border-radius:14px;background:white}
strong{font-size:30px;display:block;letter-spacing:-1px;color:#066c68}b{color:#075759}
aside{padding:17px 22px;background:#e1f1ee;border-left:4px solid #16837c;border-radius:3px 12px 12px 3px;margin:15px 0}
.scroll{overflow:auto;max-height:590px;border:1px solid #d9e3e7;border-radius:12px;background:white;margin:14px 0}
table{width:100%;border-collapse:collapse;font-size:14px;white-space:nowrap}th,td{text-align:right;padding:10px 14px;border-bottom:1px solid #e7edf0}
td:first-child,th:first-child{text-align:left}td:nth-child(2){white-space:normal;min-width:60px}th{position:sticky;top:0;background:#e7edf0;color:#31495e}tr:hover{background:#ecf7f6}
details{border-top:1px solid #d7e0e6;padding:12px 0}summary{cursor:pointer;color:#086f70;font-weight:bold}
.track{display:flex;height:32px;overflow:hidden;border-radius:6px;background:#dae3ea}.track i{display:block;background:#3575a0}.track i+i{background:#07847c}
.bar{display:grid;grid-template-columns:140px 1fr 94px;align-items:center;margin:10px 0;gap:12px}figure{background:white;border-radius:14px;margin:14px 0;padding:16px 24px}figcaption{color:#516677;font-size:14px;margin-top:12px}
footer{margin-top:32px;border-top:1px solid #d7e0e6;padding-top:12px}code{overflow-wrap:anywhere}p{margin:12px 0}
@media(max-width:780px){main{padding:12px}.cards{grid-template-columns:repeat(2,1fr)}.bar{grid-template-columns:94px 1fr 66px;font-size:13px}header{padding:24px}strong{font-size:24px}figure{padding:12px}.cards div{padding:12px}}
@media print{body{background:white}main{padding:0}header,figure,.cards,aside,tr{break-inside:avoid}*{print-color-adjust:exact}nav{display:none}.scroll{max-height:none;overflow:visible}table{font-size:10px}td,th{padding:5px}}
</style></head><body><main>""")
add(f'<header><small>RSINNER  /  VLLM-ASCEND　·　2026.12.22　·　A5-03</small><h1>外接优化内环实测 · 热更新、回滚与逐轮性能</h1><p>DeepSeek V4.1-Flash　·　AgentX 四条匿名请求重建　·　8 × Ascend 950DT　·　BS = 1　·　{fmt(start)} – {fmt(end)} 北京时间</p></header>')
add('<nav><a href="#trend">轮次曲线</a><a href="#dictionary">阶段说明</a><a href="#bridge">内环验收</a><a href="#journal">逐笔追溯</a>'+''.join(f'<a href="#s{i}">{x}</a>' for i,x in enumerate(['性能汇总','实验条件','逐轮记录','切换开销','设备与上界','证据'],1))+'</nav>')
names={'B':'原始基线','G':'融合共享专家','K':'文本模式 8192','L':'文本模式 16640','M':'强制量化 4','N':'单独扩大预算'}
descriptions={'B':'原生采样作为对照，通信量化模式 4，开启共享专家多流重叠。',
    'G':'基于 B 启用 MegaMoE 共享专家融合，关闭独立多流重叠。',
    'K':'回到非融合路径，仅加载文本模型，通信量化跟随模型默认值。',
    'L':'沿用 K，只把预填充预算从 8192 提高到 16640。',
    'M':'沿用 L，强制 MC2 合并阶段采用通信量化模式 4。',
    'N':'回到 B 的引擎参数，仅把预填充预算改成 16640。另测四个新候选。'}
labels={r['method']:r['tag'] for r in rounds if r['kind']=='screen' and r['method']!='stock'}
labels['stock']='原生'
summary_rows=[]
for ph in names:
    rr=[r for r in timeline['rounds'] if r['phase']==ph and r['confirm_no']]
    conf=part('start',ph)[0]['host']['config']
    label=labels[winner(ph)]
    hot=metric(choose(ph,winner(ph))) if winner(ph)!='stock' else None
    summary_rows.append([ph+' · '+names[ph],str(rr[0]['confirm_no'])+'–'+str(rr[-1]['confirm_no']),
                         conf['max_num_batched_tokens'],descriptions[ph],f"{metric(choose(ph))['tps']:.2f}",
                         f"{hot['tps']:.2f} · {label}" if hot else '无入围候选'])
summary_grid=grid(['阶段','复测轮号','预填充预算','配置变化','原生 tok/s','热更 tok/s'],summary_rows)
data=dict(rounds=timeline['rounds'],changes=txs,hosts=timeline['hosts'],sources=timeline['sources'],names=names,descriptions=descriptions,
          labels=labels,baseline={k:b[k] for k in ('tps','tpot','ttft')})
view=Path(__file__).with_name('timeline.html').read_text(encoding='utf-8')
for k,num in trace_totals.items():
    view=view.replace('@@'+k+'@@',f'{num:,}')
for op in ('apply','restore'):
    median=st.median(r['ms'] for r in txs if r['op']==op)
    view=view.replace('@@'+op+'_p50@@',f'{median:.2f}')
assert len(txs)==217 and len(timeline['rounds'])==327 and sum(len(paired(ph)) for ph in names)==77
add(view.replace('@@STAGES@@',summary_grid).replace('@@DATA@@',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')))
details('各阶段更新与回滚的核验范围',grid(['阶段','下发候选','候选路径命中','已回滚','回滚后有请求','仅状态确认','回滚后请求数'],
   [[ph,sum(t['op']=='apply' for t in items),f"{sum(t['fast'] for t in items):,}",len(restores),
     sum(t['requests']>0 for t in restores),sum(t['requests']==0 for t in restores),sum(t['requests'] for t in restores)]
    for ph in names for items in [[t for t in txs if t['phase']==ph]] for restores in [[t for t in items if t['op']=='restore']]]))
details('补测方法与 8 进程故障注入结果',grid(['测试条件','实际结果','范围'],[
   ['新增 Python 函数并重开控制器','输入 5 时，八进程结果均为 6 → 15 → 4 → 15 → 6，恢复中间版与初始版时 PID 不变。','本地 CPU'],
   ['过期基线或无效源码','拒绝过期写入。源码编译失败后撤销，原版仍可调用。','本地 CPU'],
   ['Rank 7 在激活前失败','其余进程已切换，控制器发出 abort。八进程恢复原版，输出均为 6。','本地 CPU'],
   ['Rank 7 提交后回报错误','控制器暂停服务，保留待处理事务，拒绝继续调用。测试程序按已决定版本重建进程组并确认，输出恢复为 15，随后成功回滚至 6。','本地 CPU']])+
   '<p>离线测试沿用本次归档中完全相同的 control.py、runtime.py、local.py。使用人工函数验证控制器和执行表，未加载推理模型。提交异常后的进程重建由测试程序显式执行，不能据此认定生产环境能自动恢复。</p>')
section(1,'性能汇总与取舍')
add('<div class="cards">')
for x,y,t in [('最低加权 TPOT',fmtm(v['tpot'])+' ms',best),('基线 / 最低 TPOT',ratio(b['tpot']/v['tpot']),'目标小于 1 ms'),('最高端到端输出',f"{speed['tps']:.2f}",fast+' · token/s'),('端到端吞吐加速',ratio(speed['tps']/b['tps']),'相对 B 原生采样')]:
    add(f'<div><small>{x}</small><strong>{y}</strong><small>{t}</small></div>')
add('</div>')
note(f"<b>{'达到' if v['tpot']<1 else '未达到'} 1 ms 目标。</b> 基线 {measures(baseline)}。{best} 的加权 TPOT 为 {v['tpot']:.3f} ms，较基线降低 {pct(1-v['tpot']/b['tpot'])}，解码速率 {v['decode']:.1f} token/s，{v['under']}/{v['n']} 个请求低于 1 ms。{fast} 的端到端吞吐最高，提升 {pct(speed['tps']/b['tps']-1)}，TTFT 从 {b['ttft']:.1f} 降至 {speed['ttft']:.1f} ms。")
if choose('N'):
    nstat=metric(choose('N'))
    first_saving=b['ttft']-nstat['ttft']
    decode_saving=(b['tpot']-nstat['tpot'])*(b['k']/b['n']-1)
    p(f"<b>建议下一轮使用 16640 的预填充预算。</b> B 和 N 的原生采样对照保持并行、投机解码与通信量化参数一致，仅将 max_num_batched_tokens 从 4096 提至 16640。每请求等待首 token 缩短 {first_saving:.1f} ms，后续生成时间缩短 {decode_saving:.1f} ms，端到端吞吐提升 {pct(nstat['tps']/b['tps']-1)}。两组分时运行，工程版本也有差别。上线前还需单独验证精度、显存和并发。")
    p(f"<b>插件的主要价值在快速试验和回滚。</b> 最低 TPOT 来自 K 的 R10，最高吞吐来自 M 的 R04。R04 在 N 组做了 {len(paired('N'))} 对复测，TPOT 降幅的 95% 区间跨零。沿用原生采样更适合作为下一轮基准。全部 {sum(map(len,runs.values()))} 个正式复测请求中，没有一条的 TPOT 低于 1 ms。")
p('下表只比较正式复测，每组固定四种长度各一条。每种配置取每个样本相同次数，至少 5 组才参与顶部排序。短筛、诊断、预热和未完成组从排名中排除。区间按四请求组重采样 1,000 次，取 95% 区间，仅描述重复波动。')
add(grid(['方案','完整组','TPOT ms ↓','组均值区间','TTFT ms ↓','输出 tok/s ↑','相对 B','卡时 / 千 token'],[summary(k,a,b) for k,a in runs.items()]))
scale=max(metric(a)['wall']/(len(a)//4) for a in runs.values())
add('<figure>')
for label,rows in runs.items():
    o=metric(rows); w=o['wall']/(len(rows)//4)
    add(f'<div class="bar"><span>{label}</span><div class="track"><i style="width:{w*o["frac"]/scale*100:.3f}%"></i><i style="width:{w*(1-o["frac"])/scale*100:.3f}%"></i></div><span>{w:.2f} 秒</span></div>')
add('<figcaption>每组 1,969 个输出 token。蓝色为等待首 token，绿色为首 token 之后的生成时间。浅灰用于对齐横轴。</figcaption></figure>')
p(f"基线的首 token 等待占总时长 {pct(b['frac'])}。{fast} 的首 token 等待占 {pct(speed['frac'])}。以下按输入长度比较基线与最低 TPOT 方案。")
per=[]
for idx in (2,0,3,1):
    a=[q for q in baseline if q['idx']==idx]
    c=[q for q in z if q['idx']==idx]
    l,h=metric(a),metric(c)
    per.append([f"{a[0]['n']:,} → {a[0]['k']}",fmtm(l['tpot']),fmtm(h['tpot']),f"{l['ttft']:.0f} → {h['ttft']:.0f}",f"{l['tps']:.1f} → {h['tps']:.1f}",ratio(h['tps']/l['tps'])])
add(grid(['输入 → 输出','基线 TPOT','最低方案 TPOT','TTFT ms','输出 tok/s','吞吐加速'],per))
details('各方案的单请求分位数',grid(['方案','请求数','TPOT P50 / P95 ms','TTFT P50 / P95 ms','总时长 P50 / P95 秒','TPOT < 1 ms'],[
    [label,len(rs),describe([q['tpot'] for q in rs]),describe([q['ttft'] for q in rs]),describe([q['wall'] for q in rs]),metric(rs)['under']] for label,rs in runs.items()]))
add('<h3>同一引擎内，热更候选带来多少变化？</h3>')
add(grid(['阶段','入围策略','配对数','TPOT 降幅','配对 95% 区间','吞吐增幅'],[paired_gain(ph) for ph in phases if paired(ph)]))
p('每对使用相同引擎、四种相同输入和相同输出长度，相邻两对交换原生与候选的先后次序。只取双方完整的配对，按对重采样 5,000 次。正数表示改善，区间跨零时无法确认收益方向。候选来自短筛，复测用于检查收益能否重现。B 未选出候选，两边均为原生采样。')
if all(choose(i) for i in 'KLM'):
    k0,l0,m0=(metric(choose(i)) for i in 'KLM')
    p(f"只看原生采样，K → L 把预算从 8192 提至 16640，TTFT 变化 {l0['ttft']-k0['ttft']:+.1f} ms，TPOT 变化 {l0['tpot']-k0['tpot']:+.3f} ms。L → M 强制通信量化模式 4，吞吐变化 {delta(m0['tps']/l0['tps']-1)}。模式 0 表示遵循模型选择，底层可能仍采用模式 4。")
if winner('N')==winner('M')=='both/index/argmax/range' and paired('N'):
    p('M 和 N 都选中 R04。它保留原来的隐藏状态索引，用 argmax 做贪心采样，并以首次失配位置确定接受的草稿前缀。只有在受控的单请求、零温度、无额外采样约束下验证过。')
    stats=[]
    for ph in 'MN':
        pairs=paired(ph)
        ds=[sum(x[j]['tpot'] for x in pairs) for j in (0,1)]
        vs=[sum(x[j]['steps'] for x in pairs) for j in (0,1)]
        stats.append([ph,delta(1-ds[1]/ds[0]),delta(vs[1]/vs[0]-1),delta((ds[1]/vs[1])/(ds[0]/vs[0])-1)])
    add(grid(['阶段','TPOT 降幅','验证步数变化','每步摊销耗时变化'],stats))
    p('只对比完整配对，验证步数由草稿计数估计。步数减少说明相同输出长度需要的验证轮数更少，可能受输出序列或投机接受长度影响。因此不能把全部 TPOT 差异归因于采样代码执行速度。')

section(2,'实验条件与基线')
p('<b>硬件</b>　单机 8 × Ascend 950DT，npu-smi 读数每卡 98,304 MiB，驱动 25.1.rc3.2。<a href="https://support.huaweicloud.com/resmgmt-modelarts/resmgmt-a5_0002.html">华为云 950DT 规格</a>列出单芯片 4 TB/s、96 GB。<a href="https://www.hiascend.com/zh/hardware/processor">昇腾 950PR 规格</a>有 1.4 与 1.6 TB/s 两种访存带宽。本机为 DT，PR 的两种规格不代表本机可调的运行档位。')
p('<b>软件</b>　镜像 quay.io/ascend/vllm-ascend:v0.34.0rc1-a5-openeuler，ID d85708de25c6。vLLM 0.34.0+empty、vllm-ascend 0.34.0rc1、torch 2.10.0+cpu 搭配 torch_npu 2.10.0.post7、CANN 9.3.0。普通设备映射无法访问 NPU，改用限时特权容器，未发布端口，宿主驱动和权重只读。')
p('<b>模型</b>　DeepSeek-V4.1-Flash-1017，官方 FP8 / FP4 权重，deepseek_v4_fp8。基线 B 使用 DP8 / TP1 / EP8、Engram CPU 卸载与共享、DSpark 五草稿、FULL_DECODE_ONLY 图模式、4096 预填充预算、共享专家多流重叠、通信量化模式 4。rsinner 注册执行点后调用原生采样作为对照，未与裸进程比较插件空载开销。')
p('<b>工作负载</b>　<a href="https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126">AgentX / Weka</a> 主轨迹与请求（零起始）为 290/642、49/6、327/163、210/793。按 64-token 哈希块确定性重建，分词器校验长度。只有四条形状，未回放原文、到达间隔、并发子代理或整库。BS=1，固定 DP rank 0，温度 0，忽略 EOS，关闭前缀缓存。')
p('<b>计时边界</b>　AsyncLLM 接收已编码的 token ID 到异步生成结束，含引擎调度和输出传输，不含 HTTP、分词和解码成文本。TTFT 到首个非空输出。TPOT = Σ(总时长 − TTFT) / Σ(输出长度 − 1)。端到端输出吞吐 = 总输出 token / Σ总时长。投机解码可一次交付多个 token，TPOT 不能解释成单次算子耗时。')
details('各组配置与实际执行的插件版本',grid(['阶段','DP / TP','分块','纯文本','通信量化','融合 MC2','共享专家重叠','插件 SHA-256 前 12 位'],[
    [r['phase'],str(c['data_parallel_size'])+' / '+str(c['tensor_parallel_size']),c['max_num_batched_tokens'],'是' if c.get('language_model_only') else '默认',x.get('combine_quant_mode',0),x.get('enable_fused_mc2',0),'是' if x.get('multistream_overlap_shared_expert') else '否',r['host']['plugin'][:12]]
    for r in part('start') for c in [r['host']['config']] for x in [c['additional_config']]]))
section(3,'逐轮实验记录')
attempts=[]
logs=(src/'run2.log').read_text(encoding="utf-8",errors="replace") if (src/'run2.log').exists() else ''
start_by={};end_by={}
for line in logs.splitlines():
    a=line.split()
    if len(a)>2 and a[0] in ['start','end'] and len(a[1])==1:
        (start_by if a[0]=='start' else end_by)[a[1]]=dt.datetime.fromisoformat(a[2]).timestamp()
for ph in phases:
    t=part('start',ph)[0]['ts']
    rd=part('ready',ph)
    elapsed=end_by.get(ph,min(end,max(q['ts'] for q in events if q['phase']==ph)))-start_by.get(ph,t)
    attempts.append([ph,expl.get(ph,'见配置档案'),fmt(start_by.get(ph,t)),round(elapsed),round(rd[0]['seconds']) if rd else '—',len(part('request',ph)),len(part('switch',ph))])
add(grid(['阶段','实验与结果','开始','占用秒','冷启秒','请求','热切换'],attempts))
csvfile('stages.csv',[dict(zip(('phase','description','begin','duration_s','ready_s','requests','switches'),r)) for r in attempts])
p('每轮的版本、TTFT、TPOT、吞吐、命中次数及回滚可在明细中追踪。B 最初要求逐 token 完全一致，连原生复跑也出现差异。G 起保留整段比对作为诊断，增加相同输入下的逐步检查。逐步检查不通过的候选不进入正式复测。')
for ph in phases:
    entries=part('round',ph)
    if not entries:continue
    scr=[r for r in entries if r['kind']=='screen' and r['method']!='stock']
    checks={r['method']:r for r in entries if r['kind']=='shadow'}
    full={r['method']:r for r in entries if r['kind']=='verify'}
    d=[]
    for r in scr:
        h=checks.get(r['method']);f=full.get(r['method'])
        d.append([r['tag'],explain.get(r['tag'],r['method']),fmtm(r['tpot']),f"{r['tps']:.1f}",'一致' if r['passed'] else '有差异',f"{h['failures']} / {h['checks']}" if h else '—',fmtm(f['tpot']) if f else '—','复测' if r['method']==winner(ph) else '未选'])
    details(ph+' · 候选筛选与逐步核对（'+str(len(d))+' 项）',grid(['轮次','假设','短筛 TPOT','短筛 tok/s','整段输出','逐步差异 / 检查','全长 TPOT','决策'],d))
    details(ph+' · 所有测量轮次（'+str(len(entries))+' 组）',grid(['全局轮','复测轮','切换号','完成时间','标签','策略','阶段','请求','TPOT ms','TTFT ms','输出 tok/s','命中 / 调用','整段输出'],[[t['round_no'],t['confirm_no'] or '—',t['switch_no'] or '初始',fmt(r['ts']),r['tag'],r['method'],r['kind'],r['n'],fmtm(r['tpot']),round(r['ttft']),round(r['tps'],2),f"{r['fast']} / {r['hits']}",'一致' if r['passed'] else '有差异或不完整'] for r,t in zip(entries,[x for x in timeline['rounds'] if x['phase']==ph])]))
p('短筛使用 1984 和 5888 两条输入，输出截到 192。全长验证及复测恢复 4 条原长度。shadow 同时计算候选和原生路径，返回原生结果，计数包含采样数、拒绝数和有效 token 的联合核对。profile 带设备事件。这两类额外开销均不参与排名。')
p('G 起从短筛选 TPOT 最低的四项并补充吞吐最高的候选。N 还复验 R10 和新增的 R15 至 R18。全长验证的吞吐至少达到本阶段 R00 的 97% 才可入围，剔除并列时可能返回不同索引的 top1 路径，再按 TPOT 最小选入交替复测。入围只代表进入复测。')
tests=sum(r.get('checks',0) for r in rounds)
bad=sum(r.get('failures',0) for r in rounds)
note(f"逐步检查 {tests:,} 次，发现 {bad:,} 次差异。基线 B 的重复请求中有 {b['same']}/{b['n']} 条与该输入的首次全长输出完全相同。逐步校验只覆盖被抽查的采样路径，不能证明不同并行或量化配置精度等价，也不等同于任务正确率。")
details('完整输出的稳定性',grid(['方案','完整匹配','占比','对照口径'],[[label,f"{metric(a)['same']}/{len(a)}",pct(metric(a)['same']/len(a)),'本阶段每个输入首次原生全长输出'] for label,a in runs.items()]))
section(4,'热更新开销与试错效率')
sw=part('switch')
rs=part('rpc')
ntrials=sum(r['kind']=='screen' and r['method']!='stock' for r in rounds)
methods={r['method'] for r in rounds if r['kind']=='screen' and r['method']!='stock'}
nfull=sum(r['kind']=='verify' and r['n']==4 for r in rounds)
cold=[r['seconds'] for r in part('ready')]
p(f"完成 {len(methods)} 种不同的代码候选，按配置重复计 {ntrials} 次短筛，{nfull} 次全长候选验证。以两小时预约计为 {len(methods)/2:.1f} 个独立代码假设/小时、{ntrials/2:.1f} 次短筛/小时、{nfull/2:.1f} 次全长验证/小时。复测和回滚不重复算新假设。")
pid_rows=[]
resident=0
for ph in phases:
    workers=part('installed',ph)+part('workers',ph)
    if not workers:continue
    uniq=[len(set((w['rows'][i]['pid'],w['rows'][i]['ptr']) for w in workers)) for i in range(8)]
    m=part('switch',ph)
    if max(uniq)==1:resident+=len(m)
    pid_rows.append([ph,workers[0]['rows'][0]['nparam'],len(workers),' / '.join(map(str,uniq)),len(m),describe([r['ms'] for r in m])])
add(grid(['阶段','Rank 0 参数张量数','快照数','每 Rank 的 PID + 权重地址组合数','切换次数','切换 P50 / P95 ms'],pid_rows))
counts=sum(r['method']=='stock' for r in sw)
p(f"成功完成 {len(sw)} 次在线执行表切换，其中 {counts} 次恢复基线。每次由 rsinner 暂停生成、同步 8 个 Rank、构建候选并提交，之后恢复生成。权重地址摘要是常驻证据，无法证明权重值完全相同。")
stages=[[name,describe([r['ms'] for r in rs if r['op']==op]),sum(r['op']==op and r['acks']==8 for r in rs)] for op,name in [('inspect','核对版本'),('prepare','准备执行表'),('activate','激活候选'),('commit','确认提交')]]
stages.append(['端到端热切换',describe([r['ms'] for r in sw]),len(sw)])
add(grid(['热更新阶段','P50 / P95（ms）','完成数'],stages))
p(f"端到端时间还含暂停、同步、权重地址检查、SQLite 落盘和恢复，子阶段分位数不能直接相加。成功引擎从驱动启动到 ready 的冷启动中位数为 {st.median(cold):.1f} 秒，至完成首次短预热的中位数为 {st.median([r['seconds'] for r in part('hot')]):.1f} 秒。")
note(f"<b>采样插件免重启率 {pct(resident/len(sw))}（{resident}/{len(sw)}）。</b> 每组的八个 Rank 分别核对进程 PID 和权重地址。整个实验还发起了 {len(phases)} 次建引擎，其中 {len(cold)} 次就绪。若把首次之后所有建引擎尝试与在线切换一起计算，免重启占比为 {pct(resident/(len(sw)+len(phases)-1))}。并行方式、算子融合和分块上限都需要重启，本次没有做整图热替换。")
def seq_log(ph):
    s=[(fmt(r['ts']),r['tag'],r['method'],r['old'][:10],r['new'][:10],f"{r['ms']:.2f}") for r in part('switch',ph)]
    return grid(['时间','标签','策略','旧版本','新版本','毫秒'],s)
details('切换与回滚流水',''.join('<b>'+ph+'</b>'+seq_log(ph) for ph in phases if part('switch',ph)))
section(5,'设备时间、成本与理想上界')
steps={}
for label,rows in runs.items():
    ph=label[0]
    method=winner(ph) if '热更' in label else 'stock'
    sample=[r for r,g in cycles(ph) if r['method']==method]
    budget=part('start',ph)[0]['host']['config']['max_num_batched_tokens']
    pre=sum(math.ceil(s['n']/budget) for s in rows[:4])
    assert all(r['hits']-r['drafts']/5==pre for r in sample),label
    verify=sum(r['drafts']/5 for r in sample)
    m=metric(rows)
    steps[label]=(pre,verify/len(sample),(m['k']-m['n'])/verify)
add('<h3>解码每步还差多少？</h3>')
add(grid(['方案','预填充调用 / 组','验证步 / 组','有效 token / 步','折算 ms / 步'],[
    [label,pre,f'{cnt:.1f}',f'{eff:.2f}',f"{metric(runs[label])['tpot']*eff:.2f}"] for label,(pre,cnt,eff) in steps.items()]))
eff=steps[best][2]
step_ms=v['tpot']*eff
note(f"<b>只提高草稿接受率仍有明显差距。</b> {best} 每步折算 {step_ms:.2f} ms，平均交付 {eff:.2f} 个有效 token。固定五个草稿，理想情况下每步最多交付六个 token。即使全部接受，保持这一耗时也约需 {step_ms/6:.2f} ms/token。要在当前平均交付量下做到 1 ms，需把每步时间降至 {eff:.2f} ms 以内。")
p('用执行点累计草稿数除以 5 估计验证步数。逐组核对总采样调用减验证步数，恰好等于按预算向上取整后的预填充分块数之和。有效交付量扣除每个请求的首 token。单步时间含调度、异步流水和尾部裁剪，属于摊销估算。')
def inside(t,windows):
    return any(s<=t<=e for s,e in windows)
urows=[['采样全段',*util(use)]]
for ph in phases:
    q=part('request',ph,kind='confirm')
    if not q:continue
    windows=[(r['ts']-r['wall'],r['ts']) for r in q]
    urows.append([ph+' 复测请求内',*util([r for r in use if inside(r['ts'],windows)])])
add(grid(['窗口','有效点数','NPU 忙率','Cube','Vector','HBM 带宽'],urows))
p(f"每次查询后间隔 5 秒，8 卡轮换。有效采样从 {fmt(use[0]['ts'])} 至 {fmt(use[-1]['ts'])}，有 {len(usage)-len(use)} 条无完整读数。以调用返回时间落入请求区间分类。NPU 忙率包括通信等待等活动，不能当作 Cube 算力利用率。短请求采样存在偏差。")
prof=[]
for r in part('workers'):
    for dev in r['rows']:
        if dev['events'] and dev['span_ms']:
            prof.append([r['phase']+' / '+r['tag'],dev['rank'],dev['events'],f"{dev['profile_ms']:.2f}",f"{dev['span_ms']:.1f}",pct(dev['profile_ms']/dev['span_ms'])])
add(grid(['单独诊断','Rank','采样步数','采样段 ms','事件跨度 ms','采样段占比'],prof))
p('P00 为原生采样，P01 为入围方案。设备事件包围 ModelRunner.sample，包含输出投影、采样与草稿校验，跨度从首次采样开始至末次采样结束。其余时间含主模型、草稿、通信与调度，无法根据事件差值继续精确拆分。')
p('下一轮优先给主模型前向、DSpark 草稿生成、MoE 跨卡通信分别加设备计时，确认哪些操作决定单步延迟。再对最慢的部分验证融合或重叠。采样仅占这次短诊断跨度的一小部分。')
# Scope: one step streams six distinct routed FFNs per layer at least once.
routed_bytes=40*6*3*5120*2304*0.5
shared_bytes=40*3*5120*2304
ideal_ms=routed_bytes/8/4e12*1e3
p(f"<b>局部带宽模型</b>　只考虑每层 6 个路由专家，40 层 × 6 × 3 × 5120 × 2304 × 0.5 字节 = {routed_bytes/1e9:.3f} GB/步。假设不同验证位置选中同一批专家、每个权重每步从 HBM 读一次且均匀分给 8 卡，按单卡 4 TB/s 的理想时间是 {ideal_ms:.3f} ms/步。若还要在活跃 Rank 读取一个完整 FP8 共享专家，仅此项另需 {shared_bytes/1e9:.3f} GB，约 {shared_bytes/4e9:.3f} ms/步，是否叠加取决于放置和重叠。")
model=[]
for label,rows in runs.items():
    a=metric(rows)
    step=steps[label][2]
    model.append([label,f'{step:.2f}',f"{step*a['tpot']:.2f}",f"{step*1000/ideal_ms:,.0f}",pct(ideal_ms/(a['tpot']*step))])
add(grid(['方案','有效 token / 步','折算 ms / 步','局部上界 tok/s','局部 SOL'],model))
p('上界 = 每步有效 token × 1000 / 理想毫秒数。局部 SOL = 理想毫秒数 / 折算每步时长。专家并集、缓存命中、量化尺度、注意力、草稿与通信均会改变结果。该比值是明确假设下的局部估算，无法代表端到端理论峰值或实测 HBM 效率。')
economy=sum(r['k'] for r in timed(requests))
tw=sum(r['wall'] for r in timed(requests))
shadowwall=sum(r['wall'] for r in requests if r['kind'] in ('shadow','profile','warm','prefill_warm'))
hotwall=sum(r['ms'] for r in sw)/1000
failed=sum(end_by[ph]-start_by[ph] for ph in end_by if not part('ready',ph))
account=[('建引擎成功至 ready',sum(cold)),('启动失败或中止的阶段',failed),('基线、短筛、验证与复测',tw),('预热、逐步比对与诊断',shadowwall),('热切换与在线回滚',hotwall)]
account.append(('设备排查、阶段间隙、审计与收尾',7200-sum(t for _,t in account)))
add('<h3>两小时用在了哪里？</h3>')
add(grid(['窗口拆解','秒','分钟','占预约比例'],[[label,f'{t:.1f}',f'{t/60:.2f}',pct(t/7200)] for label,t in account]))
p(f"累计 {economy:,} 个短筛、基线、验证及复测输出 token，按预约的 16 卡时摊销为 {16000/economy:.4f} 卡时/千 token。结果表中的纯请求成本 = 8 × 1000 / (3600 × 输出吞吐)。吞吐最优组相比基线节省 {pct(1-speed['card']/b['card'])} 纯请求卡时。未提供卡时单价，不折算金额。")
section(6,'证据与复现范围')
p('使用 npu-lock acquire 按工号排队。首次设备检查无法读取空闲卡，数秒内释放，未启动模型。两小时按补排后的有效预约窗口计算，排队时间不计。容器日志使用 UTC，表格统一为北京时间。普通容器检查、环境修复、失败阶段和安全退出都计入窗口。')
if closed:
    last=max(requests,key=lambda r:r['ts'])
    p(f"预约截至 {fmt(end)}，末条请求在 {fmt(last['ts'])} 完成，收尾脚本在 {fmt(closed)} 结束。N 最后多完成一组原生请求，计入单方案统计，配对分析排除该组。N 已记录 restored 与 done，随后引擎关闭超过剩余时限，外层命令返回 124，部分 Worker 收到 SIGTERM。已核对预约失效、实验容器清理完毕。")
    p(f"核对了 {len(requests):,} 条请求的输出长度与 SHA-256、{len(rounds)} 轮计时、{len(sw)} 次八进程切换。{len(cold)} 个 SQLite 版本库均通过完整性检查，最终版本回到各自基线，无待处理事务。事件、输出、设备采样和最终版本库四个文件与服务器端摘要一致。")
p('复现入口为 lab2/drive.py 与 lab2/plugin.py。每次冷启动保留配置、运行代码归档及日志。使用 rsinner 的 Slots 和 Loop，外层配置切换由进程编排脚本负责。当前执行点在采样阶段，未在线替换捕获图内原生算子。')
add('<p>'+ '　'.join(f'<a href="rsinner/results/run2h/{x}" download>{t}</a>' for x,t in [('results.csv','复测汇总'),('stages.csv','实验阶段'),('requests.csv','逐请求 CSV'),('rounds.csv','逐轮 CSV'),('changes.csv','版本切换 CSV'),('records.jsonl','原始事件流'),('usage.jsonl','设备采样'),('audit.json','数据核对')])+'</p>')
add('<p><a href="rsinner/results/run2h/transactions.csv" download>217 笔事务 CSV</a>　<a href="rsinner/results/run2h/timeline.json" download>轮次与八进程回执明细</a>　<a href="rsinner/results/run2h/cpu_checks.json" download>本地故障注入记录</a></p>')
add('<footer>rsinner / Ascend 实验记录　·　数据仅适用于本次模型、输入形状和单请求负载。详细结果可展开查看。</footer></main></body></html>')
doc='\n'.join(outputs).replace(' 热更 的',' 热更方案的').replace(' 热更 每步',' 热更方案每步')
(out/'rsinner-DSV41-AgentX-2h.html').write_text(doc,encoding='utf-8')
print(best,fast,len(requests),len(rounds),len(sw))
