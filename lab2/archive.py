"""Package only this run's deliverables. Does not connect to a server."""
from pathlib import Path
import csv, json, hashlib, re, zipfile
from html.parser import HTMLParser
from audit import audit
from analysis2 import src,root,events,requests,rounds,part,phases,choose
from report import out,runs,outputs,closed

class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.links=[]
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.add(attrs['id'])
        if tag=='a':self.links.append(attrs['href'])

if __name__=='__main__':
    assert closed and (src/'rc-N.txt').exists()
    result=audit()
    assert all(p['restored_to_base'] for p in result['phases'].values() if p['ready'])
    page=out/'rsinner-DSV41-AgentX-2h.html'
    doc=page.read_text(encoding='utf-8')
    assert '�' not in doc and '见配置档案' not in doc
    h=Links()
    h.feed(doc)
    for link in h.links:
        if link.startswith('#'):assert link[1:] in h.ids
        elif not link.startswith('https://'):assert (out/link).exists(),link
    for file,n in [('rounds',len(rounds)),('requests',len(requests)),('changes',len(part('switch'))),
                   ('results',len(runs)),('stages',len(phases)),('transactions',len(part('switch')))]:
        with (src/(file+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            assert len(list(csv.DictReader(f)))==n
    keep={'records.jsonl','tokens.jsonl','samples.json','usage.jsonl','preflight.log','run2.log',
          'new-cards.txt','driver.txt','started2.txt','finished2.txt','deadline.txt','image2.txt',
          'check-N.log','check.log','devices2.txt','audit.json','requests.csv','rounds.csv','changes.csv',
          'stages.csv','results.csv','remote.sha256','transactions.csv','timeline.json','cpu_checks.json'}
    files=[page,root/'pyproject.toml',root/'demo.py',root/'lab2'/'timeline.html']
    files.extend((root/'tests').glob('test_*.py'))
    files.extend(f for f in (root/'lab2').iterdir() if f.suffix in ('.sh','.py'))
    files.extend((root/'rsinner').glob('*.py'))
    for f in src.iterdir():
        if f.name in keep or re.fullmatch(r'(?:code|used|until|rc|engine|loop|override)-[A-N]\.(?:tar\.gz|txt|sqlite|log|json)',f.name):
            files.append(f)
    assert keep.issubset({f.name for f in files})
    notes="""# DeepSeek V4.1-Flash × rsinner × vLLM-Ascend

解压后直接打开根目录的 HTML。CSV 与原始记录位于 rsinner/results/run2h。
离线重算只需要 Python 3.10+ 标准库，在根目录执行以下命令。

    python -X utf8 rsinner/lab2/audit.py
    python -X utf8 rsinner/lab2/report.py

results 为完整复测组汇总。stages 为冷启动阶段，rounds 为测量轮次，changes 为在线切换。
round_no 为 327 个全局轮次编号，confirm_no 专指 167 轮正式复测。每个复测轮执行四条请求。
按 switch_no 或 tx 可从 requests、rounds 和 changes 关联 transactions。初始版本无下发事务。
transactions 的 seq_start 至 seq_commit 对应 loop-阶段.sqlite 中 events 的序号。
timeline.json 按测量轮和切换号记录对应关系，workers 列按 Rank 0 到 7 排列切换前后的 sample 对象 ID。
4 个文件的服务器端 SHA-256 存于 remote.sha256。CPU 检查为后续单独补测，不计入 NPU 阶段。
在 rsinner 子目录运行以下命令可以重做本地 CPU 测试。第一条命令会更新 cpu_checks.json。

    python -X utf8 -m lab2.fault_check
    python -X utf8 -m unittest discover -s tests -v

requests.csv 按 phase 和 seq 关联 tokens.jsonl。records.jsonl 保留各事件时间与版本。
rounds 的 passed 对比整段输出。B 的 valid 也检查整段匹配，G 以后按命中、请求数和逐步检查判定。
samples 为四条匿名轨迹重新构造的 token ID。证据包不含原始数据集、模型、镜像或访问凭据。
每个 code-阶段.tar.gz 是该阶段启动时的代码，code-阶段.txt 可核对 Python 文件摘要。
版本库中的 pending、head、events 和 versions 分别用于核对中间事务、最终版本、提交轨迹与快照。
归档中的启动脚本记录了本次环境和路径。初次容器未能读卡，实际运行容器的设置参见 container.sh。
不要直接复用已过期的预约时间和启动脚本。图内模型和驱动依赖均由服务器环境提供。
"""
    archive=out/'rsinner-DSV41-AgentX-2h-evidence.zip'
    hashes=[]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr('README.md',notes)
        for f in sorted(files):
            data=f.read_bytes()
            name=f.relative_to(out).as_posix()
            z.writestr(name,data)
            hashes.append(hashlib.sha256(data).hexdigest()+'  '+name)
        z.writestr('SHA256SUMS.txt','\n'.join(hashes)+'\n')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        assert all(not x.startswith(('tmp/','/')) and '..' not in x.split('/') for x in z.namelist())
        print('Archive validated',len(z.namelist()),archive.stat().st_size)
