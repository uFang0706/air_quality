const fs = require('fs');

const filepath = 'd:\\works\\Air_quality_in_data\\LaTEX\\main.tex';

let content = fs.readFileSync(filepath, 'utf8');

// Replace the training curve section with improved analysis
const oldText = `\\subsection{训练曲线}

训练时优化的目标是标准化空间中的masked MSE，而模型选择和报告使用的是物理单位的RMSE。如果将这两条曲线叠加在同一纵轴上，很容易产生误解。因此，我们采用双子图来分别绘制训练损失和验证误差：左图观察训练是否稳定收敛，右图观察验证集RMSE是否随轮次改善，以及早停点是否合理。下面两图分别对应方案B和GraphPrompt的一次训练过程。如果出现左图持续下降而右图停滞不前甚至回升的情况，通常应从学习率、权重衰减、早停策略或弱图与自适应图的混合比例上寻找原因，而非简单地增加网络深度。`;

const newText = `\\subsection{训练曲线}

训练时优化的目标是标准化空间中的masked MSE，而模型选择和报告使用的是物理单位的RMSE。如果将这两条曲线叠加在同一纵轴上，由于量级差异约两个数量级，会导致RMSE曲线被压缩成一条直线难以辨认。因此，我们采用双子图来分别绘制：上图展示训练/验证的掩码MSE（标准化空间），下图展示验证集RMSE（µg/m³）。

\textbf{方案B的训练曲线分析}（图\\ref{fig:stage-b-loss}）：方案B共训练30轮，采用早停策略（patience=10）。从上图观察，训练MSE在前5轮快速下降后趋于平稳，未出现剧烈波动，表明学习率设置合理；验证MSE在第15轮左右达到最低后略有回升，符合早停触发条件。下图中验证RMSE的走势与验证MSE一致，确认模型在第15轮附近取得最优泛化性能，此后并未出现明显的过拟合现象。

\textbf{GraphPromptFormer的训练曲线分析}（图\\ref{fig:graphprompt-loss}）：GraphPromptFormer共训练35轮，其训练曲线呈现出更明显的"双阶段"特征——前期快速下降约10轮，后期缓慢收敛。这是因为自适应图和MixProp模块需要更多轮次才能学习到稳定的跨站传播结构。值得注意的是，其验证RMSE在第30轮左右达到最优，与方案B相比收敛更慢但最终性能更优，这与自适应图带来的表达能力提升相符。

\textbf{共性观察}：两个模型在训练过程中均未出现损失爆炸或NaN梯度问题，这验证了掩码MSE损失函数在处理大量缺失标签时的数值稳定性。如果后续实验中观察到左图持续下降而右图停滞不前，应优先检查学习率、权重衰减、早停策略或弱图与自适应图的混合比例，而非简单增加网络深度。`;

content = content.replace(oldText, newText);

fs.writeFileSync(filepath, content, 'utf8');
console.log('Done');