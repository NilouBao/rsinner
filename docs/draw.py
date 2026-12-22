from PIL import Image,ImageDraw,ImageFont
from html import escape
from pathlib import Path
import math
root=Path(__file__).parent
W,H=1500,1390
im=Image.new('RGB',(W*2,H*2),'#f3f6fa')
d=ImageDraw.Draw(im)
s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
ink='#112941';gray='#455f79';blue='#225dc0';green='#007967';orange='#a5550c';purple='#6745a0';white='#ffffff';edge='#ccd9e7'
def box(x,y,w,h,c=white,b=None,r=16):
    d.rounded_rectangle((2*x,2*y,2*(x+w),2*(y+h)),2*r,c,b,2)
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{b or "none"}"/>')
def t(x,y,v,n=22,c=ink,b=0,center=False):
    f=ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if b else '')+'.ttc',2*n)
    d.text((2*x,2*y),v,font=f,anchor='mm' if center else 'lm',fill=c)
    s.append(f'<text x="{x}" y="{y+n*.34}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" font-size="{n}" font-weight="{700 if b else 400}" text-anchor="{"middle" if center else "start"}" fill="{c}">{escape(v)}</text>')
def arrow(x,y,X,Y,c=blue):
    a=math.atan2(Y-y,X-x)
    pts=[(X,Y)]+[(X-12*math.cos(a+i),Y-12*math.sin(a+i)) for i in (.49,-.49)]
    d.line((2*x,2*y,2*X,2*Y),c,5)
    d.polygon([(2*u,2*v) for u,v in pts],c)
    s.append(f'<path d="M{x} {y} L{X} {Y}" stroke="{c}" stroke-width="2.5"/><polygon points="'+ ' '.join(f'{u},{v}' for u,v in pts)+f'" fill="{c}"/>')
def mid(x,y,v,n=22,c=ink,b=0):t(x,y,v,n,c,b,True)
box(0,0,W,H,'#f3f6fa',r=0)
box(0,0,W,136,ink,r=0)
t(48,50,'rsinner   /   推理优化内环架构',40,white,1)
t(50,102,'控制器管理版本与事务，常驻 Worker 在已注册的执行点切换实现。',23,'#cfdfef')
t(1190,52,'v0.1.0   /   当前实现',24,white,1)
t(1190,100,'Qwen3.5-4B  ·  Eager',21,'#b3d5ff')
box(40,166,1420,92,white,edge)
t(65,212,'实验调用方',26,ink,1)
t(245,212,'demo.py   /   experiment()',23,blue,1)
t(632,212,'提交候选代码',22)
arrow(782,212,829,212)
t(852,212,'运行推理并记录结果',22)
arrow(1074,212,1121,212)
t(1146,212,'保留版本或主动恢复',22)
arrow(530,259,530,291)
box(40,292,990,266,'#e7effe','#c5d6f5')
t(64,327,'01    通用控制器   ·   Loop',26,blue,1)
t(724,327,'control.py  /  runtime.py',20,gray)
for i,(a,b) in enumerate([('校验版本','base 与 head 比对'),('规划变更','沿显式依赖找消费者'),('协调事务','汇总所有 Rank 回执')]):
    x=62+i*325
    box(x,359,294,94,white)
    mid(x+147,386,a,23,ink,1);mid(x+147,423,b,20,gray)
    if i<2:arrow(x+296,406,x+323,406)
t(65,486,'正常路径',20,blue,1)
t(185,486,'暂停  →  检查  →  准备候选  →  激活  →  持久化提交决定  →  确认  →  恢复',21)
t(65,527,'异常路径',20,blue,1)
t(185,527,'提交前可撤销的错误触发 abort。状态无法确认时锁定后续变更。',21)
arrow(1031,401,1071,401,purple)
box(1072,292,388,266,'#f1ecfa','#ded1f1')
t(1095,328,'持久化   ·   SQLite',26,purple,1)
for i,(a,b) in enumerate([('versions','源码清单与哈希'),('head','已决定的版本'),('pending','未结束事务'),('events','回执、耗时与评测')]):
    t(1096,382+44*i,a,20,purple,1);t(1227,382+44*i,b,20)
arrow(531,559,531,591)
box(40,592,1420,265,white,edge)
t(65,626,'02    适配层   ·   Adapter',26,blue,1)
t(696,626,'统一接口    pause()    /    broadcast()    /    resume()',21,gray)
for i,(a,b,c,e,col,bg) in enumerate([
('Local','双进程测试通过','多进程管道 → Slots.rpc','合成函数验证一致性与故障恢复',green,'#e4f5f0'),
('Offline','单 Rank 实验','CPU 直调  ·  NPU collective_rpc','同步推理结束后切换，独占调用',blue,'#edf3ff'),
('VLLMAdapter','模拟接口通过','AsyncLLM + 外部流量控制','宿主负责排空请求和设备同步',orange,'#fff2e3')]):
    x=62+i*470
    box(x,660,434,170,bg)
    t(x+18,690,a,24,col,1);t(x+18,727,b,20,col,1)
    t(x+18,769,c,20);t(x+18,803,e,20,gray)
arrow(749,858,749,891)
box(40,892,1420,277,white,edge)
t(64,926,'03    常驻 Worker   ·   热更新运行时',26,blue,1)
t(841,926,'vllm.py   /   probe.py   /   runtime.py',20,gray)
box(64,963,404,103,'#edf3ff')
mid(266,992,'WorkerExtension',23,blue,1)
mid(266,1032,'rsi_install  /  rsi_transition',20)
arrow(470,1015,511,1015)
box(514,963,420,103,'#e4f5f0')
mid(724,992,'Slots   ·   可替换执行表',23,green,1)
mid(724,1032,'staged 候选   /   live 当前   /   previous 旧版',18)
box(976,963,460,103,'#f0f3f7')
mid(1206,992,'宿主推理框架负责',23,ink,1)
mid(1206,1032,'模型权重、缓存、设备流与通信资源',20,gray)
arrow(724,1067,724,1090,green)
for x,w,v in [(64,184,'模型前向'),(285,247,'compute_logits'),(569,310,'post_logits  插件'),(916,200,'采样 / argmax'),(1153,283,'输出 Token')]:
    box(x,1092,w,55,green if x==569 else ink,r=10);mid(x+w/2,1119,v,21,white,1)
    if x<1153:arrow(x+w+2,1120,x+w+34,1120,green)
box(40,1197,697,150,'#e4f5f0','#c3e6dc')
box(761,1197,699,150,'#fff2e3','#f0dbc2')
t(64,1230,'CPU 已验证    /    真实 vLLM 扩展注入',24,green,1)
t(64,1275,'Transformers 前向    ·    Token  11 → 42 → 11',22)
t(64,1314,'PID 127 与 723 个参数张量的地址摘要保持一致',21,gray)
t(786,1230,'NPU 待验证    /    vLLM-Ascend 0.34.0rc1',24,orange,1)
t(786,1275,'LLM.generate → NPU Worker → 插件 → 采样',22)
t(786,1314,'单卡 Eager 脚本已实现，尚无 NPU 成功日志',21,gray)
s.append('</svg>')
(root/'architecture.svg').write_text('\n'.join(s),encoding='utf8')
im.save(root/'architecture.png')
im.resize((900,834)).save(root/'preview.png')
