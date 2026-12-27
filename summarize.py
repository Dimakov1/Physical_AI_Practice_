"""Сводка и рисунки из журналов TensorBoard и фактических траекторий."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path('results')
RUNS = ['baseline','max_iters_500','box_target_strong','qpos_strong','gripper_strong']
LABELS = ['Базовая модель','500 итераций','Доставка ×5','Поза ×100','Сближение ×4']
CHANGES = ['—','—','env_cfg.reward_config.scales.box_target = 40.0',
           'env_cfg.reward_config.scales.robot_target_qpos = 30.0',
           'env_cfg.reward_config.scales.gripper_box = 16.0']
COLORS = ['#214664','#678699','#007F72','#BC5026','#7059AD']
BASE = dict(box_target=8.,gripper_box=4.,robot_target_qpos=.3,no_floor_collision=.25)


def read_run(name, idx):
    folder = Path('logs') / name
    dest = ROOT / name
    cfg = json.loads((folder/'settings.json').read_text())
    iters = 500 if idx==1 else 1001
    expected = BASE.copy()
    if idx>1:
        key, value = CHANGES[idx].split(' = ')
        expected[key.split('.')[-1]]=float(value)
    assert cfg['weights']==expected and cfg['seed']==1 and cfg['native']
    assert cfg['iterations']==iters and cfg['num_envs']==64
    assert (folder/f'model_{iters-1}.pt').exists()
    seconds = float((folder/'elapsed.txt').read_text())
    events = EventAccumulator(str(folder),size_guidance={'scalars':0}).Reload()
    values = events.Scalars('Train/mean_reward')
    steps = np.array([v.step for v in values])
    rewards = np.array([v.value for v in values])
    assert np.isfinite(rewards).all() and steps[-1]==iters-1 and (np.diff(steps)>0).all()
    np.savetxt(dest/'reward.csv',np.c_[steps,rewards],fmt=['%d','%.8f'],delimiter=',',
               header='iteration,mean_reward',comments='')
    eps = np.genfromtxt(dest/'episodes.csv', delimiter=',',names=True)
    traj = np.genfromtxt(dest/'trajectory.csv', delimiter=',',names=True)
    assert np.array_equal(eps['seed'],np.arange(42,52))
    for row in eps:
        ep = traj[traj['episode']==row['episode']]
        assert len(ep)==row['steps'] and 0<len(ep)<=150
        err = sum((ep[d][-1]-ep['t'+d][-1])**2 for d in 'xyz')**.5
        assert np.isclose(err,row['final_error']) and row['success']==int(err<.05)
        assert row['lift']==int(ep['z'].max()>.2)
    return dict(name=name,steps=steps,rewards=rewards,seconds=seconds,eps=eps,
                success=int(eps['success'].sum()),lift=int(eps['lift'].sum()),
                near=int((eps['min_gap']<.012).sum()),err=np.median(eps['final_error'])*100)


def export(data):
    base=data[0]
    with (ROOT/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';')
        writer.writerow(['Эксперимент','Изменения в коде','Команда запуска','mean_reward',
                         'SR','Δ mean_reward','Δ SR (п.п.)','Время (с)','Сближение < 1,2 см',
                         'Подъём > 20 см','Медиана ошибки (см)','Поведение'])
        for i,d in enumerate(data):
            name=d['name']
            cmd=f'python3 train.py --native --device cpu --exp_name {name}'
            if i==1:
                cmd+=' --max_iters 500'
            v=d['rewards'][-1]
            k=d['success']
            gap=100*np.median(d['eps']['min_gap'])
            height=100*d['eps']['max_height'].max()
            note=f"Медиана минимального зазора {gap:.2f} см, макс. высота центра куба {height:.2f} см. Подъём в {d['lift']} эп., доставка в {k}." 
            writer.writerow([name,CHANGES[i],cmd,f'{v:.4f}',f'{k}/10',
                             f"{v-base['rewards'][-1]:+.4f}" if i else '—',
                             (k-base['success'])*10 if i else '—',round(d['seconds'],1),
                             d['near'],d['lift'],round(d['err'],2),note])
            print(name,round(v,3),k,d['near'],d['lift'],round(d['err'],2),round(d['seconds'],1))


def plots(data):
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5df',
        'axes.labelcolor':'#334B5A','text.color':'#193647','xtick.color':'#44586A','ytick.color':'#44586A'})
    fig,axes=plt.subplots(2,2,figsize=(12,7.6))
    fig.subplots_adjust(left=.085,right=.97,bottom=.11,top=.81,hspace=.55,wspace=.24)
    fig.text(.055,.923,'Как менялась средняя награда',fontsize=21,weight='bold')
    fig.text(.055,.87,'Светлая линия — данные TensorBoard, тёмная — скользящее среднее за 25 итераций. Шкалы по вертикали различаются.',fontsize=10)
    for i,ax in enumerate(axes.flat,1):
        for j in [0,i]:
            d=data[j]
            y=d['rewards']
            x=d['steps']+1
            color=COLORS[j] if j!=1 else '#B57517'
            ax.plot(x,y,color=color,lw=1,alpha=.27)
            ax.plot(x[24:],np.convolve(y,np.ones(25)/25,'valid'),color=color,lw=2,
                    ls='--' if j==1 else '-',label=LABELS[j])
        ax.set_title(LABELS[i]+' и базовая модель',loc='left',weight='bold',pad=10)
        ax.set_xlim(0,1010)
        ax.grid(axis='y',alpha=.23)
        ax.set_xlabel('Итерация')
        ax.legend(frameon=False,fontsize=9,loc='best')
    fig.savefig(ROOT/'learning.png',dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,5.1))
    fig.subplots_adjust(left=.21,right=.97,top=.76,bottom=.18)
    fig.text(.055,.89,'Конечная ошибка в десяти эпизодах',fontsize=20,weight='bold')
    fig.text(.055,.81,'Расстояние между центром куба и целью в сантиметрах. Порог успеха — строго меньше 5 см.',fontsize=11)
    for i,d in enumerate(data):
        for j,error in enumerate(d['eps']['final_error']*100):
            ax.add_patch(plt.Rectangle((j-.48,i-.46),.96,.92,color='#087969' if error<5 else '#E7EFF4'))
            ax.text(j,i,f'{error:.1f}',va='center',ha='center',color='white' if error<5 else '#173A4D',fontsize=12)
    ax.set(xlim=(-.5,9.5),ylim=(4.5,-.5),xticks=range(10),xticklabels=range(42,52),
           yticks=range(5),yticklabels=LABELS,xlabel='Seed эпизода')
    ax.tick_params(length=0,pad=8)
    ax.spines['bottom'].set_visible(False)
    fig.savefig(ROOT/'episodes.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    data=[read_run(name,i) for i,name in enumerate(RUNS)]
    export(data)
    plots(data)
