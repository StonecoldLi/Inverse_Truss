from typeset07 import *
from statistics import median,mean
# 27
start()
h('3.7  截面参数变化与响应灵敏度')
sub('3.7.1  相邻杆件截面互换的方向导数')
para(r'结构模型修正需要根据响应变化确定参数的修正方向。为检验 B11 对局部参数的敏感性，取表 3-19 的 9 个原结构，在同一角节点的两根等截面上弦杆上分别取 $A_1=(1+\alpha)A$、$A_2=(1-\alpha)A$。固定 C06 的节点力，在 $\alpha=\pm0.15$ 时互换两杆截面。两种状态的总响应综合误差为 13.07%，两状态之差的综合误差却为 117.01%。')
para(r'记上标撇号为在 $\alpha=0$ 处对参数求导。由式（3-2）可得')
eq(r'\mathbf K_{ff}\mathbf u_f^\prime=-\mathbf K_{ff}^\prime\mathbf u_f')
eq(r'\mathbf N^\prime=\mathbf D^\prime\mathbf B_f\mathbf u_f+\mathbf D\mathbf B_f\mathbf u_f^\prime,\quad \mathbf R^\prime=\mathbf B_c^{\mathrm T}\mathbf N^\prime')
para('采用 0.002、0.001 和 0.0005 三档步长作中心差分，有限元差分与解析导数的最大相对差依次为 3.65×10⁻⁶、9.12×10⁻⁷ 和 2.28×10⁻⁷。模型取最小步长的差分，相邻两档之差与有限元导数范数之比最大为 6.29×10⁻⁷。')
fig('tangent','相邻上弦杆截面互换方向的响应导数对比（横线为中位数）',124)
tg=rows(R/'dev/tangent.csv')
def tangent(q,t):
    z=[r for r in tg if r['channel']==q]
    return [t,pct(mean(float(r['rel']) for r in z)),pct(median(float(r['ratio']) for r in z)),floats(median(float(r['cos']) for r in z),3).replace('-','−'),str(sum(int(r['flip']) for r in z))+'/'+str(len(z))]
table('预测与有限元方向导数的比较',['响应','平均误差/%','范数比中位数/%','余弦中位数','余弦为负'],[tangent(q,t) for q,t in zip('uNR',['位移','轴力','反力'])],[20,33,36,31,28],size=10,lines=15)
para('图 3-16 和表 3-23 表明，位移导数范数比的中位数不足 1%，且有 20 组的预测方向与有限元方向成钝角。沿 X 向分区调整截面与交换两根相邻杆件的截面时，总响应误差均显著低于增量误差。')
# 28
start()
sub('3.7.2  固定观测位置下的逐杆灵敏度')
para(r'进一步对全部 16 304 根杆逐杆求导。各结构分别固定有限元解中竖向位移、轴力和支座反力绝对值最大的分量，取其带符号值为观测量。令 $\beta_i=\Delta A_i/A_i$，外力保持不变，截面信息按变化后的健康状态输入模型。令观测量为 $s=\mathbf l^{\mathrm T}\mathbf u_f+\mathbf c^{\mathrm T}\mathbf N+s_0$，应用伴随法[8]，在原截面处有')
eq(r'\mathbf K_{ff}^{\mathrm T}\boldsymbol\lambda=\mathbf l+\mathbf B_f^{\mathrm T}\mathbf D\mathbf c,\qquad \frac{\partial s}{\partial\beta_i}=N_i\left[c_i-(\mathbf B_f\boldsymbol\lambda)_i\right]')
para(r'式中，$\mathbf l$、$\mathbf c$ 为对应观测分量的系数，$s_0$ 为常数。对约束分量 $j$ 的反力，取 $\mathbf l=\mathbf 0$、$\mathbf c=\mathbf B_c\mathbf e_j$、$s_0=-F_{c,j}$。网络梯度用自动微分求得。取全杆同向、两杆互换和随机正负三个方向，步长为 $10^{-4}$ 时，两法各自与中心差分的归一差分别不超过 $2.74\times10^{-7}$ 和 $6.12\times10^{-7}$。')
gs=rows(R/'dev/grad_summary.csv')
def gg(q,t):
    z=[r for r in gs if r['channel']==q and r['zero']=='0']
    med=lambda k:median(float(r[k]) for r in z)
    return [t,len(z),pct(med('rel')),pct(med('ratio')),floats(med('cos'),3),floats(mean(float(r['intersect10']) for r in z))]
table('各观测分量的截面梯度及高灵敏度杆件比较',['观测量','组数','误差/%','范数比/%','方向余弦','前十重合数'],[gg(q,t) for q,t in zip('uNR',['竖向位移','轴力','支座反力'])],[26,15,24,26,25,31],size=10.1,lines=16)
note('注  误差、范数比和方向余弦取中位数。前十重合数为两种方法按灵敏度绝对值选出的前十根杆件的平均重合数。非零导数的差分核验以相应梯度的范数归一化。')
fig('gradmap','平面网架 127 号节点竖向位移最敏感的十根杆件（红色）',144)
para('如表 3-24 所示，位移最敏感的十根杆件平均仅重合 0.96 根。图 3-17 为 1 768 杆网架的一次预测，蓝点为观测节点，两组杆件未重合。')
para('三例柱面网架的最大反力均出现在唯一的 X 向约束处。由整体平衡，该反力与截面无关，故九组预测的余弦和重合数均无定义。有限元梯度与反力幅值之比小于 5×10⁻¹⁴，B11 则为 2.93%～15.07%。这说明即使网络自身的梯度通过差分核验，仍不能据此确定实际结构的参数更新方向。')
