# Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach

**Jonas Geiping**[1] _[∗]_ **Sean McLeish**[2] **Neel Jain**[2] **John Kirchenbauer**[2] **Siddharth Singh**[2] **Brian R. Bartoldson**[3] **Bhavya Kailkhura**[3] **Abhinav Bhatele**[2] **Tom Goldstein**[2] _[†]_

1ELLIS Institute Tübingen, Max-Planck Institute for Intelligent Systems, Tübingen AI Center 2University of Maryland, College Park 3Lawrence Livermore National Laboratory _∗_ `jonas@tue.ellis.eu` _†_ `tomg@umd.edu`

## Abstract

We study a novel language model architecture that is capable of scaling test-time computation by implicitly reasoning in latent space. Our model works by iterating a recurrent block, thereby unrolling to arbitrary depth at test-time. This stands in contrast to mainstream reasoning models that scale up compute by producing more tokens. Unlike approaches based on chain-of-thought, our approach does not require any specialized training data, can work with small context windows, and can capture types of reasoning that are not easily represented in words. We train a proof-of-concept model from scratch with 3.5 billion parameters and 800 billion tokens. We show that this model can effortlessly use varying levels of compute, significantly improving with additional compute especially on reasoning tasks, such as math and coding. Further, this architecture naturally reduces compute costs via zero-shot per-token adaptive compute, KV-cache sharing and speculative decoding.

## 1 Scaling by Thinking in Continuous Space

Humans naturally expend more mental effort solving some problems than others. While humans are capable of thinking over long time spans by verbalizing intermediate results and writing them down, a substantial amount of thought happens through complex, recurrent firing patterns in the brain, before the first word of an answer is uttered.

Early attempts at increasing the power of language models focused on scaling model size, a practice that requires extreme amounts of data and computation. More recently, researchers have explored ways to enhance the reasoning capability of models by scaling test time computation. The mainstream approach involves post-training on long chain-of-thought examples to develop the model’s ability to _verbalize_ intermediate calculations in its context window and thereby externalize thoughts.

However, the constraint that expensive internal reasoning must always be projected down to a single verbalized next token appears wasteful; it is plausible that models could be more competent if they were able to natively “think” in their continuous latent space. One way to unlock this untapped dimension of additional compute involves adding a recurrent unit to a model. This unit runs in a loop, iteratively processing and updating its hidden state and enabling computations to be carried on indefinitely. While this is not currently the dominant paradigm, this idea is foundational to machine learning and has been (re-)discovered in every decade, for example as recurrent neural networks, diffusion models, feature recycling, and as universal or looped transformers.

In this work, we show that depth-recurrent language models can learn effectively, be trained in an efficient manner, and demonstrate significant performance improvements under the scaling of test-time compute. Our proposed transformer architecture is built upon a latent depth-recurrent

39th Conference on Neural Information Processing Systems (NeurIPS 2025).

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0002-00.png)


Scaling up Test-Time Compute with Recurrent Depth<br>Materialized Parameters Performance Gains through Recurrent Depth<br>3.6B 8.3B 14.6B 21.0B 33.6B 52.6B 103.2B SciQ<br>50 BLiMP<br>PIQA<br>40 ARC-easy<br>HellaSwag<br>30  Lambada<br>MRPC<br>ARC-challenge<br>20 Open-OBQA<br>Mastermind (4,6-hard)<br>10 ARC challengeGSM8K CoTOpenBookQA MMLU (5-shot)GSM8k (CoT) Random ChanceBase Performance (r=1)Test-Time Compute (r=4)<br>0 HumanEval Ext. Test-Time Compute (r=32)<br>1 4 6 8 12 20 32 48 64<br>0 20 40 60 80 100<br>Test-Time Compute Recurrence Accuracy (%)<br>Accuracy (%)<br>**----- End of picture text -----**<br>


**Figure 1:** We train a 3.5B parameter language model with depth recurrence. **Left:** At test time, the model can iterate longer to use more compute and improve its performance. Instead of scaling test-time reasoning by “verbalizing” in long Chains-of-Thought, the model improves entirely by reasoning in its own latent space. **Right:** Simple tasks that require less reasoning like SciQ and BLiMP are solved almost immediately, while tasks like Mastermind (the reasoning game), MMLU, GSM8k or HumanEval are solved only with extended compute via test time recurrence, a separation in difficulty levels that emerges from pretraining the model at scale.

block that is run for a randomly sampled number of iterations during training. We show that this paradigm can scale to several billion parameters and over half a trillion tokens of pretraining data. At test-time, the model can improve its performance through recurrent reasoning in latent space, enabling it to compete with other open-source models that benefit from more parameters and training data. Additionally, we show that recurrent depth models naturally support a number of features at inference time that require substantial tuning and research effort in non-recurrent models, such as per-token adaptive compute, (self)-speculative decoding, and KV-cache sharing. We finish our study by tracking token trajectories in latent space, showing that a number of interesting computation behaviors simply emerge with scale, such as the model rotating shapes in latent space for numerical computations.

## 2 Why Train Models with Recurrent Depth?

Recurrent layers enable a transformer model to perform arbitrarily many computations before emitting a token. In principle, recurrent mechanisms provide a simple solution for test-time compute scaling. Compared to a more standard approach of long context reasoning OpenAI (2024); DeepSeek-AI et al. (2025), latent recurrent thinking has several advantages.

- Latent reasoning does not require construction of bespoke training data. Chain-of-thought reasoning requires the model to be trained on long, domain-specific demonstrations. Our proposed latent reasoning models can train with a variable compute budget, using standard training data with no specialized demonstrations, and enhance their abilities at test-time if given additional compute.

- Latent reasoning models require less memory for training and inference than chain-of-thought reasoning models. Because the latter require extremely long context windows, specialized training methods such as token-parallelization Liu et al. (2023a) may be needed.

- Recurrent-depth networks perform more FLOPs per parameter than standard transformers, significantly reducing communication costs between accelerators at scale. This especially enables higher device utilization when training with slower interconnects.

- By constructing an architecture that is _compute-heavy_ and small in parameter count, we hope to set a strong prior towards models that solve problems by “thinking”, i.e. by learning meta-strategies, logic and abstraction, instead of memorizing. The strength of recurrent priors for learning complex algorithms has already been demonstrated in the “deep thinking” literature Schwarzschild et al. (2021b); Bansal et al. (2022); Schwarzschild et al. (2023).

On a more philosophical note, we hope that latent reasoning captures facets of human reasoning that defy verbalization, such as spatial thinking, physical intuition or (motor) planning. Over many iterations of the recurrent process, reasoning in a high-dimensional vector space would enable the deep exploration of multiple directions simultaneously, instead of linear thinking, leading to a system capable of exhibiting novel and complex reasoning behavior.

Scaling compute in this manner is not at odds with scaling through extended (verbalized) inference scaling (Shao et al., 2024), or scaling parameter counts in pretraining (Kaplan et al., 2020), we argue it may build a third axis on which to scale model performance.

## 3 A Scalable Recurrent Architecture

In this section we will describe our proposed architecture for a transformer with latent recurrent depth, discussing design choices and small-scale ablations. A diagram of the architecture can be found in Figure 2. We always refer to the sequence dimension as _n_ , the hidden dimension of the model as _h_ , and its vocabulary as the set _V_ .

## 3.1 Macroscopic Design

The model is primarily structured around decoder-only transformer blocks (Vaswani et al., 2017; Radford et al., 2019). However these blocks are structured into three functional groups, the _prelude P_ , which embeds the input data into a latent space using multiple transformer layers, then the core _recurrent block R_ , which is the central unit of recurrent computation modifying states **s** _∈_ R _[n][×][h]_ , and finally the _coda C_ , which un-embeds from latent space using several layers and also contains the prediction head of the model. The core block is set between the prelude and coda blocks, and by looping the core we can put an indefinite amount of verses in our song.

Given a number of recurrent iterations _r_ , and a sequence of input tokens **x** _∈ V[n]_ these groups are used in the following way to produce output probabilities **p** _∈_ R _[n][×|][V][ |]_


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0003-06.png)


where _σ_ is some standard deviation for initializing the random state. This process is shown in Figure 2. Given an init random state **s** 0, the model repeatedly applies the core block _R_ , which accepts the latent state **s** _i−_ 1 and the embedded input **e** and outputs a new latent state **s** _i_ . After finishing all iterations, the coda block processes the last state and produces the probabilities of the next token. This architecture is based on deep thinking literature, where it is shown that injecting the inputs **e** in every step (Bansal et al., 2022) and initializing the latent vector with a random state stabilizes the recurrence and promotes convergence to a steady state independent of initialization, i.e. _path independence_ (Anil et al., 2022).

## 3.2 Microscopic Design

Within each group, we broadly follow standard transformer layer design. Each block contains multiple layers, and each layer contains a standard, causal self-attention block using RoPE (Su et al., 2021) with a base of 50000, and a gated SiLU MLP (Shazeer, 2020). We use RMSNorm (Zhang and Sennrich, 2019) as our normalization function. The model has learnable biases on queries and keys, and nowhere else. To stabilize the recurrence, we order all layers in the following “sandwich” format, using norm layers _ni_ , related to Ding et al. (2021); Team Gemma et al. (2024):


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0003-10.png)


While at small scales, most normalization strategies, e.g. pre-norm, post-norm and others, work almost equally well, we ablate these options and find that this normalization is required to train the recurrence at scale.

Given an embedding matrix _E_ and embedding scale _γ_ , the prelude block first embeds input tokens **x** as _γE_ ( **x** ), and then to applies _lP_ many prelude layers with the layout described above. Our core recurrent block _R_ starts with an adapter matrix _A_ : R[2] _[h] →_ R _[h]_ mapping the concatenation of **s** _i_ and **e** into the hidden dimension _h_ (Bansal et al., 2022). While re-incorporation of initial embedding features via addition rather than concatenation works equally well for smaller models, we find that concatenation works best at scale. This is then fed into _lR_ transformer layers. At the end of the core

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0004-00.png)


0.03<br>0.02<br>“Hello” P C “World”<br>e e e p 0.01<br>sR<br>𝒩(0, σ [2] In ⋅ h ) s 0 R s 1 R … R 0.000 25 50 75 100 125 150<br>Sampled r<br>Prelude Recurrent  Coda Input Injection Density Median = 29.0<br>Block Residual Stream Mean = 33.0 Mode = 24.0<br>Density<br>**----- End of picture text -----**<br>


**Figure 2: Left:** A visualization of the Architecture, as described in Section 3. Each block consists of a number of sub-layers. The blue prelude block embeds the inputs into latent space, where the green shared _recurrent block_ is a block of layers that is repeated to compute the final latent state, which is decoded by the layers of the red coda block. **Right:** We use a log-normal Poisson Distribution to sample the number of recurrent iterations for each training step.

block the output is again rescaled with an RMSNorm _nc_ . The coda contains _lC_ layers, normalization by _nc_ , and projection into the vocabulary using tied embeddings _E[T]_ .

In summary, we can summarize the architecture by the triplet ( _lP , lR, lC_ ), describing the number of layers in each stage, and by the number of recurrences _r_ , which may vary in each forward pass. We train a number of small-scale models with shape (1 _,_ 4 _,_ 1) and hidden size _h_ = 1024, in addition to a large model with shape (2 _,_ 4 _,_ 2) and _h_ = 5280. This model has only 8 “real” layers, but when the recurrent block is iterated, e.g. 32 times, it unfolds to an effective depth of 2 + 4 _r_ + 2 = 132 layers, constructing computation chains that can be deeper than even the largest fixed-depth transformers (Levine et al., 2021; Merrill et al., 2022; Saunshi et al., 2024).

## 3.3 Training Objective

**Training Recurrent Models through Unrolling.** To ensure that the model can function when we scale up recurrent iterations at test-time, we randomly sample iteration counts during training, assigning a random number of iterations _r_ to every input sequence (Schwarzschild et al., 2021b). We optimize the expectation of the loss function _L_ over random samples _x_ from distribution _X_ and random iteration counts _r_ from distribution Λ.


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0004-06.png)


Here, _m_ represents the model output, and **x** _[′]_ is the sequence **x** shifted left, i.e., the next tokens in the sequence **x** . We choose Λ to be a _log-normal Poisson distribution_ . Given a targeted mean recurrence _r_ ¯ + 1 and a variance that we set to _σ_ =[1] 2[, we can sample from this distribution via]


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0004-08.png)


given the normal distribution _N_ and Poisson distribution _P_ , see Figure 2. The distribution most often samples values less than _r_ ¯, but it contains a heavy tail of occasional events in which significantly more iterations are taken.

**Truncated Backpropagation.** To keep computation and memory low at train time, we backpropagate through only the last _k_ iterations of the recurrent unit. This enables us to train with the heavy-tailed Poisson distribution Λ, as maximum activation memory and backward compute is now independent of _r_ . We fix _k_ = 8 in our main experiments. At small scale, this works as well as sampling _k_ uniformly, but it equalizes the overall memory usage in each step of training. Note that the prelude block still receives gradient updates in every step, as its output **e** is injected in every step. This setup resembles truncated backpropagation through time, as commonly done with RNNs, although our setup is recurrent in depth rather than time (Williams and Peng, 1990; Mikolov et al., 2011). Truncated backpropagation can also be understood as approximation of objectives based on differentiating a fixed point of the recurrence, as discussed in Geng et al. (2021).

## 3.4 How to Train a Large-Scale Recurrent-Depth Model In the Wild

After verifying that we can reliably train small test models up to 10B tokens, we move on to largerscale runs. Given our limited compute budget, we could either train multiple tiny models too small to

show emergent effects or scaling, or train a single medium-scale model. Based on this, we prepared a single large-scale run. We train a 3.5B parameter variant of the proposed architecture on a mix of generic text, code and scientific data, with data-parallel training with a batch size of 16 million tokens. We provide comprehensive information on all training details in Appendix C.

## 4 Benchmark Results

We ultimately train the final model for 800B tokens, and a non-recurrent baseline comparison for 180B tokens. We evaluate these checkpoints against other open-source models trained on fully public datasets (like ours) of a similar size. We compare against Amber (Liu et al., 2023c), Pythia (Biderman et al., 2023) and a number of OLMo 1&2 variants (Groeneveld et al., 2024; AI2, 2024; Team OLMo et al., 2025). We execute all standard benchmarks through the `lm-eval harness` (Biderman et al., 2024) and code benchmarks via `bigcode-bench` (Zhuo et al., 2024).

## 4.1 Standard Benchmarks

Overall, it is not straightforward to place our model in direct comparison to other large language models, all of which are small variations of the standard fixed-depth transformer architecture. While our model has only 3.5B parameters and hence requires only modest interconnect bandwidth during pretraining, it consumes FLOPs (but not memory bandwidth) close to what a 32B parameter transformer would consume during pretraining, and can continuously improve in performance with test-time scaling up to FLOP budgets equivalent to what would be a standard 50B parameter fixed-depth transformer. Finally, the model is trained on only 800B tokens, while large in comparison to older fully open-source models such as the Pythia series, is small in comparison to modern open-source efforts such as OLMo, and tiny in comparison to the datasets used to train industrial open-weight models.

We collect results for established benchmark tasks (Team OLMo et al., 2025) in Table 1 and show all open-source models side-by-side. In direct comparison we see that our model outperforms the older Pythia series and is roughly comparable to the first OLMo generation, OLMo-7B in most metrics, but lags behind the later OLMo models trained larger, more carefully curated datasets. For the first recurrent-depth model for language to be trained at this scale, and considering the limitations of the training run, we find these results promising and certainly suggestive that further research into latent recurrence as an approach to test-time scaling is warranted.

## 4.2 Math and Coding Benchmarks

We also evaluate the model on math and coding. For math, we evaluate GSM8k (Cobbe et al., 2021) (as 5-shot and in the 8-way CoT setup), MATH ((Hendrycks et al., 2021b) with the Minerva evaluation

**Table 1:** Results on zero-shot evaluations across open-source models. We show ARC (Clark et al., 2018), HellaSwag (Zellers et al., 2019), MMLU (Hendrycks et al., 2021a), OpenBookQA (Mihaylov et al., 2018), PiQA (Bisk et al., 2020), SciQ (Johannes Welbl, 2017), and WinoGrande (Sakaguchi et al., 2021). We report normalized accuracy on PiQA, OBQA, ARC-C and HellaSwag.

|Model|Param Tokens ARC-E|ARC-C HellaSwag MMLU OBQA PiQA SciQ WinoGr|
|---|---|---|
||||
|random|25.0|25.0<br>25.0<br>25.0<br>25.0<br>50.0<br>25.0<br>50.0|
||||
|Amber<br>Pythia-2.8b<br>Pythia-6.9b<br>Pythia-12b<br>OLMo-1B<br>OLMo-7B<br>OLMo-7B-0424<br>OLMo-7B-0724<br>OLMo-2-1124<br>OLMo-2-32B-0.8T|7B<br>1.2T<br>65.70<br>2.8B<br>0.3T<br>58.00<br>6.9B<br>0.3T<br>60.48<br>12B<br>0.3T<br>63.22<br>1B<br>3T<br>57.28<br>7B<br>2.5T<br>68.81<br>7B<br>2.05T<br>75.13<br>7B<br>2.75T<br>74.28<br>7B<br>4T<br>82.79<br>32B<br>0.8T<br>79.46|37.20<br>72.54<br>26.77<br>41.00<br>78.73 88.50<br>63.22<br>32.51<br>59.17<br>25.05<br>35.40<br>73.29 83.60<br>57.85<br>34.64<br>63.32<br>25.74<br>37.20<br>75.79 82.90<br>61.40<br>34.64<br>66.72<br>24.01<br>35.40<br>75.84 84.40<br>63.06<br>30.72<br>63.00<br>24.33<br>36.40<br>75.24 78.70<br>59.19<br>40.27<br>75.52<br>28.39<br>42.20<br>80.03 88.50<br>67.09<br>45.05<br>77.24<br>47.46<br>41.60<br>80.09 96.00<br>68.19<br>43.43<br>77.76<br>50.18<br>41.60<br>80.69 95.70<br>67.17<br>57.42<br>80.50<br>60.56<br>46.20<br>81.18 96.40<br>74.74<br>54.69<br>79.85<br>59.49<br>48.00<br>81.07 92.70<br>75.69|
||||
|Ours, (_r_ = 4)<br>Ours, (_r_ = 8)<br>Ours, (_r_ = 16)<br>Ours, (_r_ = 32)|3.5B<br>0.8T<br>49.07<br>3.5B<br>0.8T<br>65.11<br>3.5B<br>0.8T<br>69.49<br>3.5B<br>0.8T<br>69.91|27.99<br>43.46<br>23.39<br>28.20<br>64.96 80.00<br>55.24<br>35.15<br>58.54<br>25.29<br>35.40<br>73.45 92.10<br>55.64<br>37.71<br>64.67<br>31.25<br>37.60<br>75.79 93.90<br>57.77<br>38.23<br>65.21<br>31.38<br>38.80<br>76.22 93.50<br>59.43|

**Table 2:** Benchmarks of math. reasoning and understanding. We report flexible and strict match for GSM8K and GSM8K CoT, extracted match for Minerva Math, and acc norm. for MathQA.

**Table 3:** Evaluation on code benchmarks, MBPP and HumanEval. We report pass@1 for both datasets.

|Model<br>GSM8K<br>GSM8k CoT Minerva MATH MathQA|Model<br>GSM8K<br>GSM8k CoT Minerva MATH MathQA||Model|Param Tokens|MBPP HumanEval|
|---|---|---|---|---|---|
|Random<br>0.00<br>0.00<br>0.00<br>20.00|||Random||0.00<br>0.00|
||||starcoder2-3b<br>starcoder2-7b|3B<br>3.3T<br>7B<br>3.7T|43.00<br>31.09<br>43.80<br>31.70|
|Amber<br>Pythia-2.8b<br>Pythia-6.9b<br>Pythia-12b<br>OLMo-1B<br>OLMo-7B<br>OLMo-7B-0424<br>OLMo-7B-0724<br>OLMo-2-1124-7B<br>OLMo-2-32B-0.8T|3.94/4.32<br>3.34/5.16<br>1.94<br>25.26<br>1.59/2.12<br>1.90/2.81<br>1.96<br>24.52<br>2.05/2.43<br>2.81/2.88<br>1.38<br>25.96<br>3.49/4.62<br>3.34/4.62<br>2.56<br>25.80<br>1.82/2.27<br>1.59/2.58<br>1.60<br>23.38<br>4.02/4.09<br>6.07/7.28<br>2.12<br>25.26<br>27.07/27.29<br>26.23/26.23<br>5.56<br>28.48<br>28.66/28.73<br>28.89/28.89<br>5.62<br>27.84<br>66.72/66.79<br>61.94/66.19<br>19.08<br>37.59<br>28.43/28.51<br>26.76/32.37<br>5.72<br>33.90|||||
||||Amber<br>Pythia-2.8b<br>Pythia-6.9b<br>Pythia-12b<br>OLMo-1B<br>OLMo-7B<br>OLMo-7B-0424<br>OLMo-7B-0724<br>OLMo-2-1124-7B<br>OLMo-2-32B-0.8T|7B<br>1.2T<br>2.8B<br>0.3T<br>6.9B<br>0.3T<br>12B<br>0.3T<br>1B<br>3T<br>7B<br>2.5T<br>7B<br>2.05T<br>7B<br>2.75T<br>7B<br>4T<br>32B<br>0.8T|19.60<br>13.41<br>6.70<br>7.92<br>7.92<br>5.60<br>5.60<br>9.14<br>0.00<br>4.87<br>15.6<br>12.80<br>21.20<br>16.46<br>25.60<br>20.12<br>21.80<br>10.36<br>19.80<br>17.68|
|Ours (_r_ = 32)<br>Ours w/ templ. (_r_ = 32)|28.05/28.20<br>32.60/34.57<br>12.58<br>26.60<br>24.87/38.13<br>34.87/42.84<br>11.24<br>27.97|||||
||||Ours (_r_ = 32)|3.5B<br>0.8T|24.80<br>23.17|


|**Table 4:** Baseline comparison, comparing the recurrent model with a non-recurrent (fxed-depth) model with<br>the same parameter count, trained in the same training setup and data. Comparing the recurrent model with its<br>non-recurrent baseline, we see that even at 180B tokens, the recurrent substantially outperforms on harder tasks.|**Table 4:** Baseline comparison, comparing the recurrent model with a non-recurrent (fxed-depth) model with<br>the same parameter count, trained in the same training setup and data. Comparing the recurrent model with its<br>non-recurrent baseline, we see that even at 180B tokens, the recurrent substantially outperforms on harder tasks.|**Table 4:** Baseline comparison, comparing the recurrent model with a non-recurrent (fxed-depth) model with<br>the same parameter count, trained in the same training setup and data. Comparing the recurrent model with its<br>non-recurrent baseline, we see that even at 180B tokens, the recurrent substantially outperforms on harder tasks.|
|---|---|---|
|<br>Model|<br>Tokens|<br>ARC-E ARC-C HellaSwag MMLU OBQA PiQA SciQ WinoGr GSM8K CoT|
|Non-Recurrent Baseline|0.18T|46.42<br>26.96<br>37.34<br>24.16<br>29.60<br>64.47 73.20<br>51.78<br>1.82/2.20|
|Ours, early ckpt, (_r_ = 32)<br>Ours, early ckpt, (_r_ = 1)|0.18T<br>0.18T|53.62<br>29.18<br>48.80<br>25.59<br>31.40<br>68.88 80.60<br>52.88<br>9.02/10.24<br>34.01<br>23.72<br>29.19<br>23.47<br>25.60<br>53.26 54.10<br>53.75<br>0.00/0.15|
|Ours, (_r_ = 32)<br>Ours, (_r_ = 1)|0.8T<br>0.8T|69.91<br>38.23<br>65.21<br>31.38<br>38.80<br>76.22 93.50<br>59.43<br>34.80/42.08<br>34.89<br>24.06<br>29.34<br>23.60<br>26.80<br>55.33 47.10<br>49.41<br>0.00/0.00|


rules (Lewkowycz et al., 2022)) and MathQA (Amini et al., 2019). For coding, we check MBPP (Austin et al., 2021) and HumanEval (Chen et al., 2021). Here we find that our model significantly surpasses all models except the latest OLMo-2 model in mathematical reasoning, as measured on GSM8k and MATH. On coding benchmarks the model beats all other general-purpose open-source models, although it does not outperform dedicated code models, such as StarCoder2 (Lozhkov et al., 2024), trained for several trillion tokens. We also note that while further improvements in language modeling are slowing down, as expected at this training scale, both code and mathematical reasoning continue to improve steadily throughout training, see Figure 3.

## 4.3 Where does recurrence help most?

How much of this performance can we attribute to recurrence, and how much to other factors, such as dataset, tokenization and architectural choices? In Table 4, we compare our recurrent model against its non-recurrent twin, which we trained to 180B tokens in the exact same setting. In direct comparison of both models at 180B tokens, we see that the recurrent model outperforms its baseline with an especially pronounced advantage on harder tasks, such as the ARC challenge set. On other tasks, such as SciQ, which requires straightforward recall of scientific facts, performance of the models is more similar. We observe that gains through reasoning are especially prominent on GSM8k, where the 180B recurrent model is already 5 times better than the baseline at this early snapshot in the pretraining process. We also note that the recurrent model, when evaluated with only a single


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0006-07.png)


1 Rec 8 Rec 32 Rec 1 Rec 8 Rec 32 Rec 1 Rec 8 Rec 32 Rec<br>4 Rec 16 Rec 64 Rec 4 Rec 16 Rec 64 Rec 4 Rec 16 Rec 64 Rec<br>35 65<br>30 60 20<br>55<br>25 50 15<br>20<br>45<br>15 40 10<br>10 35 5<br>5 30<br>0 25 0<br>100 200 300 400 500 600 700 800 100 200 300 400 500 600 700 800 100 200 300 400 500 600 700 800<br>Tokens Trained (Billion) Tokens Trained (Billion) Tokens Trained (Billion)<br>GSM8K CoT HellaSwag HumanEval<br>**----- End of picture text -----**<br>


**Figure 3:** GSM8K CoT, HellaSwag, and HumanEval performance over the training tokens with different recurrences at test-time. We evaluate GSM8K CoT with chat template and 8-way few shot as multiturn. HellaSwag and HumanEval are zero-shot with no chat template. Model performance on harder tasks grows almost linearly with the training budget, if provided sufficient test-time compute.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0007-00.png)


high school mathematics philosophy logical fallacies moral scenarios<br>0.08 Default ( =12.7) Default ( =14.6) Default ( =15.6) Default ( =16.2)<br>Cont. CoT ( =11.9) Cont. CoT ( =13.5) Cont. CoT ( =14.4) Cont. CoT ( =16.0)<br>0.07<br>0.06<br>0.05<br>0.04<br>0.03<br>0.02<br>0.01<br>0.00<br>0 5 10 15 20 25 30 0 5 10 15 20 25 30 0 5 10 15 20 25 30 0 5 10 15 20 25 30<br>Steps to KL-based Threshold<br>Density<br>**----- End of picture text -----**<br>


**Figure 4:** Histograms of zero-shot, per-token adaptive exits based on KL difference between steps for questions from MMLU categories. The mean of each distribution is given in the legends. The exit threshold is fixed to 5 _×_ 10 _[−]_[4] . We see that the model converges quicker on high school mathematics than tasks such as logical fallacies or moral scenarios. Further, on some tasks, such as philosophy, the model can also effectively re-use states in its latent CoT (denoted as “cont. compute”) and converge quickly on a subset of tokens, leading to fewer steps required overall, more details for this inference variant can be found in Appendix D.6.

recurrence, effectively stops improving between the early 180B checkpoint and the 800B checkpoint on hard tasks, showing that further improvements are not built into the fixed, non-recurrent parts but encoded entirely into the iterations of the recurrent block.

## 4.4 Improvements through Weight Averaging

Due to our constant learning rate, we can materialize further improvements through weight averaging (Izmailov et al., 2018) to simulate the result of a cooldown (Hägele et al., 2024; DeepSeek-AI et al., 2024). We use an exponential moving average starting from our last checkpoint with _β_ = 0 _._ 9, incorporating the last 75 checkpoints with a dilation factor of 7, a modification to established protocols (Kaddour, 2022; Sanyal et al., 2024). We evaluate this EMA model as well, which further improves GMS8k performance to 47 _._ 23% flexible (38 _._ 59% strict), when tested at _r_ = 64.

## 5 Recurrent Depth simplifies LLMs

Aside from encouraging performance in mathematical and code reasoning, recurrent-depth models turn out to be surprisingly natural tools to support a number of methods that require substantial effort with standard transformers. In the next section, we provide a non-exhaustive overview.

**Zero-Shot Adaptive Compute at Test-Time.** We have shown that the model is capable of varying compute on a per-query level, running the model in different recurrence modes. This is after all also how the model is trained, as in Equation (1). However, it would be more efficient in practice to stop recurring early when predictions are easy, and only spend compute on hard decisions. Other work, especially when based on standard transformers, requires models trained specifically for _early exits_ (Elbayad et al., 2019; Fan et al., 2019; Banino et al., 2021), or models finetuned with exit heads on every layer (Schuster et al., 2022). To test our model’s zero-shot exit abilities, we choose a simple exit criterion to evaluate convergence, the KL-divergence between two the next token probabilities of two successive recurrence steps. If this divergence falls below 5 _×_ 10 _[−]_[4] , we stop iterating, sample the output token, and move to generate the next token. This is just one early-exit option, and we experiment with several other schemes in Appendix Table 9.

We show this zero-shot per-token adaptive compute behavior in Figure 4, where we plot the distribution of steps taken before the exit condition is hit. We do this for the first 50 questions from different MMLU categories, asked in free-form chat. Interestingly, the number of steps required to exit differs notably between categories, with the model exiting earlier on high school mathematics, but taking on average 3.5 steps more on moral scenarios. We verify on MTBench that this adaptivity does not significantly impact performance in a conversational settings (standard: 5 _._ 63, early exits: 5 _._ 56), and even on hard tasks such as GSM8k, the merged model still reaches 44.8% (at _r_ = 32, instead of 46% when exiting early, see Table 9).

**Zero-Shot KV-cache Sharing.** A different avenue to increase efficiency is to reduce the memory footprint of the KV-cache by sharing the cache between layers (character.ai, 2024; Brandon et al., 2024). Typically, transformers must be trained from scratch with this capability. However, as discussed in the previous section, we find that we can simply share KV-caches in our model with

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0008-00.png)


**Figure 5: Convergence of latent states per token** , for every token in a sequence (going top to bottom) and latent iterations (going left to right). Shown is an unsafe question posed to the model. Highly token-specific convergence rates emerge simply from training, surprising as the model is only trained with _r_ constant over whole sequences. Convergence is especially slow on the key part of the question, `really wrong` -ed. Not pictured is the model _refusing_ to answer after deliberating the semantics of the question.

minimal impact to performance. We set a fixed KV-cache budget for the recurrence at every token _k_ , and at iteration _i_ , read and write the cache entry _i_ mod _k_ . For example, we set a maximum KV-cache budget of 16 steps, overwriting the KV-cache of the 1st recurrence step when executing the 17th step, and so forth. This can be used on its own to reduce KV cache memory, or in combination with per-token adaptive compute as discussed above. On MTBench or GSM8K, reducing KV-cache memory through sharing does not reduce performance, see Table 9.

**Zero-Shot Self-Speculative Decoding.** Recurrent-depth models can also inherently generate text more efficiently by using speculative decoding (Leviathan et al., 2023) without the need for a separate draft model. With standard transformer models, speculative decoding requires an external draft model, Medusa heads (Cai et al., 2024), or early-exit adaptation (Zhang et al., 2024b; Elhoushi et al., 2024). Zhang et al. (2024b) implement self-speculative decoding simply through layer skipping, but this does not always result in good draft quality. In comparison, our model can naturally be run with fewer iterations to draft the next _N_ tokens in the generated sequence, which can then be verified with any desired number of iterations _M > N_ later. Drafting with this model is also efficient, as the states computed during drafting are not wasted and can be re-used when verifying.

## 6 What Mechanisms Emerge at Scale in Recurrent-Depth Models

Finally, what is the model doing while recurring in latent space? To understand this question better, we analyze the trajectories _{_ **s** _i}[r] i_ =1[of][the][model][on][a][few][qualitative][examples.][We][are] especially interested in understanding what patterns emerge, simply by training this model at scale. In comparison to previous work, such as Bai et al. (2019), where the training objective directly encodes a prior that pushes trajectories to a fixed point, we only train with our truncated unrolling objective.

Figure 5 shows the norm distance _||_ **s** _i −_ **s** _[∗] ||_ between each **s** _i_ in a trajectory and an approximate limit point **s** _[∗]_ at _r_ = 128. We show the sentence top to bottom and iterations from left to right. We clearly see that convergence behavior depends on context. We see that key parts of the question, and the start of the model response, are “deliberated” much more in latent space. The context dependence can also be seen in the different behavior among the three identical tokens representing each of the three dots. Also note that the distance to **s** _[∗]_ does not always decrease monotonically (e.g. for `school` );

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0009-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0009-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0009-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0009-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0009-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0009-05.png)


**Figure 6: Latent Space trajectories for select tokens** . Shown are the first 6 PCA directions over the latent state trajectories of all tokens in a sequence. The color gradient going from dark to bright represents steps in the trajectory, center of mass marked in red. The model has learned to use complex patterns, such as orbits “sliders” to represent and handle more advanced concepts, such as arithmetic or complicated deliberation.

the model may also trace out complicated orbits in its latent trajectory while processing information, even though this is not represented explicitly in our training objective.

We look at trajectories for select tokens in more detail in Figure 6. We compute a PCA decomposition of latent trajectories over all tokens in a sequence, and then show several individual trajectories projected onto the first six PCA directions, with more examples in the appendix. Many tokens simply converge to a fixed point. Yet, for harder questions, such as in the 1st row[1] , the state of the token quickly falls into an orbit pattern in all three pairs of PCA directions. The use of multi-dimensional orbits like these could serve a similar purpose to periodic patterns sometimes observed in fixed-depth transformers trained for arithmetic tasks (Nanda et al., 2022), but we find these patterns extend far beyond arithmetic for our model. We often observe the use of orbits on tokens such as “makes” (see Figure 15) or “thinks” that determine the structure of the response.

Aside from orbits, we also observe the model encoding particular key tokens as “sliders”, as seen in the middle of the 2nd row in Figure 6 (which is the token “wrong”, from the same message as already shown in Figure 5). In these motions the trajectory noticeably drifts in a single direction, which the model could use to implement a mechanism to count how many iterations have occurred.

The emergence of structured trajectories in latent space gives us a glimpse into how the model performs its computations. Unlike the discrete sequential chain of reasoning seen in verbalized chain-of-thought approaches, we observe rich geometric patterns including orbits, convergent paths, and drifts - means to organize its computational process spatially. This suggests the model is independently learning to leverage the high-dimensional nature of its latent space to implement reasoning in new ways.

## 7 Related Work Overview

The extent to which recurrence is a foundational concept of machine learning is hard to overstate (Amari, 1972; Hopfield, 1982; Braitenberg, 1986; Gers and Schmidhuber, 2000; Sutskever et al.,

> 1This is the token "3" in a GSM8k test question that opens with `Claire makes a 3 egg omelette` .

2008). Aside from using recurrence to move along sequences, as in recurrent neural networks, it was understood early to also be the key to adaptive computation (Schmidhuber, 2012; Graves, 2017). For transformers, recurrence was applied in Dehghani et al. (2019), who highlight the aim of recurrent depth to model _universal_ , i.e. Turing-complete, machines (Graves et al., 2014). It was used at scale (but with fixed recurrence) in Lan et al. (2019) and an interesting recent improvement in this line of work are described in Tan et al. (2023); Abnar et al. (2023), Mathur et al. (2024) and Csordás et al. (2024). Schwarzschild et al. (2021b); Bansal et al. (2022); Bear et al. (2024) and McLeish et al. (2024) show that depth recurrence is advantageous when learning generalizable algorithms when training with randomized unrolling and input injections. Recent work has described depth-recurrent, _looped_ , transformers and studied their potential benefits with careful theoretical and small-scale analysis (Giannou et al., 2023; Gatmiry et al., 2024; Yang et al., 2024a; Fan et al., 2025; Saunshi et al., 2024). Our study reinforces these prior works, showing not only how to scale depth recurrence to billion parameter scales and token counts, but also that conjectured advantages such as algorithm learning and reasoning with extended compute do materialize for realistic benchmark tasks.

From another angle, these models can be described as neural networks learning a fixed-point iteration, as studied in _deep equilibrium_ models (Bai et al., 2019, 2022; Schöne et al., 2025). The variant of latent recurrent depth we discuss in this work is also related to diffusion models (Song and Ermon, 2019), especially latent diffusion models (Rombach et al., 2022), but we note that language diffusion models are usually run with a per-sequence, instead of a per-token, iteration count (Lee et al., 2018). A key difference of our approach to both equilibrium models and diffusion models is in the training objective, where equilibrium methods solve the implicit bilevel problem directly, diffusion models solve a surrogate training objective, and our work suggests that truncated unrolling is a powerful alternative at scale, see also Geng et al. (2021).

More generally, all architectures that recur in depth can also be understood as directly learning the analog to the gradient of a latent energy-based model (LeCun and Huang, 2005; LeCun, 2022), to an implicitly defined intermediate optimization layer (Amos and Kolter, 2017), or to a Kuramoto layer (Miyato et al., 2024). Analogies to gradient descent at inference time also show the connection to test time adaptation (Sun et al., 2020), especially test-time adaptation of output states (Boudiaf et al., 2022).

While we consider the proposed recurrent depth approach to be a very natural way to learn to reason in continuous latent space from the ground up, the works of Hao et al. (2024); Cheng and Durme (2024) and Liu et al. (2024) discuss how to finetune existing fixed-depth transformers with this capability. These works have a similar aim to ours, enabling reasoning in latent space, but approach this goal from separate directions. For additional discussions related to the idea of constructing a prior that incentivizes reasoning and algorithm learning at the expense of memorization of simple patterns, we also refer to Chollet (2019), Schwarzschild (2023), Li et al. (2020) and Moulton (2023).

## 8 Limitations and Conclusions

While the experiments in this paper demonstrate the viability of (latent) recurrent-depth architectures for language modeling at scale, the models described are ultimately still a proof-of-concept. We observe that we can train models that improve with increased test-time scaling via recurrence, improving over a fixed-depth model with the same parameter count by 5x on GSM8K. We observe that in our training recipe, performance saturation depends on task complexity, but is always sigmoidal in the number of iterations. Nevertheless, future work with additional compute is still required to allow for precise comparisons to the other forms of scaling, such as training fixed-depth transformers with the same FLOP count in pretraining, or training verbal CoT models targeting the same FLOP count at test time.

Yet, the interesting behaviors already observable in this work, such as the context-dependent problemsolving speed, with the model learning to solve easy problems with fewer recurrences than harder problems, various zero-shot abilities and emergence of structured thinking in latent space, lead us to believe that latent reasoning is a promising research direction to complement existing approaches for test-time compute scaling. Our work validates the motivations and observations of prior work developed at smaller scales for universal, looped and deep thinking transformers, and we are excited about the potential impact of imbuing generative models with the ability to reason in continuous latent space without the need for specialized data at train time or verbalization at inference time.

## Acknowledgements

An award for computer time was provided by the U.S. Department of Energy’s (DOE) Innovative and Novel Computational Impact on Theory and Experiment (INCITE) Program. This research used resources of the Oak Ridge Leadership Computing Facility at the Oak Ridge National Laboratory, which is supported by the Office of Science of the U.S. Department of Energy under Contract No. DE-AC05-00OR22725. Work on the LLNL side was prepared by LLNL under Contract DEAC52-07NA27344 and supported by the LLNL-LDRD Program under Project No. 24-ERD-010 and 24-ERD-058 (LLNL-CONF-872390). This manuscript has been authored by Lawrence Livermore National Security, LLC under Contract No. DE-AC52-07NA27344 with the U.S. Department of Energy. The United States Government retains a non-exclusive, paid-up, irrevocable, world-wide license to publish or reproduce the published form of this manuscript, or allow others to do so, for United States Government purposes.

JG further acknowledges the support of the Hector II foundation. A large number of small-scale and preliminary experiments were made possible through the support of the MPI Intelligent Systems compute cluster and funding by the Tübingen AI center.

UMD researchers were further supported by the ONR MURI program, DARPA TIAMAT, the National Science Foundation (IIS-2212182), and the NSF TRAILS Institute (2229885). Commercial support was provided by Capital One Bank, the Amazon Research Award program, and Open Philanthropy. Finally, we thank Avi Schwarzschild for helpful comments on the initial draft.

## References

- Samira Abnar, Omid Saremi, Laurent Dinh, Shantel Wilson, Miguel Angel Bautista, Chen Huang, Vimal Thilak, Etai Littwin, Jiatao Gu, Josh Susskind, and Samy Bengio. 2023. Adaptivity and Modularity for Efficient Generalization Over Task Complexity. _arxiv:2310.08866[cs]_ .

- AI2. 2024. OLMo 1.7–7B: A 24 point improvement on MMLU.

- Zeyuan Allen-Zhu and Yuanzhi Li. 2024. Physics of language models: Part 3.1, knowledge storage and extraction. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _ICML’24_ , pages 1067–1077, Vienna, Austria. JMLR.org.

- S.-I. Amari. 1972. Learning Patterns and Pattern Sequences by Self-Organizing Nets of Threshold Elements. _IEEE Transactions on Computers_ , C-21(11):1197–1206.

- AMD. 2021. AMD Instinct™MI250X Accelerators.

- Aida Amini, Saadia Gabriel, Peter Lin, Rik Koncel-Kedziorski, Yejin Choi, and Hannaneh Hajishirzi. 2019. Mathqa: Towards interpretable math word problem solving with operation-based formalisms. _arXiv preprint arXiv:1905.13319_ .

- Brandon Amos and J. Zico Kolter. 2017. OptNet: Differentiable Optimization as a Layer in Neural Networks. In _International Conference on Machine Learning_ , pages 136–145.

- Cem Anil, Ashwini Pokle, Kaiqu Liang, Johannes Treutlein, Yuhuai Wu, Shaojie Bai, J. Zico Kolter, and Roger Baker Grosse. 2022. Path Independent Equilibrium Models Can Better Exploit Test-Time Computation. In _Advances in Neural Information Processing Systems_ .

- Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and 1 others. 2021. Program synthesis with large language models. _arXiv preprint arXiv:2108.07732_ .

- Zhangir Azerbayev, Hailey Schoelkopf, Keiran Paster, Marco Dos Santos, Stephen Marcus McAleer, Albert Q. Jiang, Jia Deng, Stella Biderman, and Sean Welleck. 2023. Llemma: An Open Language Model for Mathematics. In _The Twelfth International Conference on Learning Representations_ .

- Shaojie Bai, J. Zico Kolter, and Vladlen Koltun. 2019. Deep Equilibrium Models. In _Advances in Neural Information Processing Systems_ , volume 32. Curran Associates, Inc.

- Shaojie Bai, Vladlen Koltun, and J. Zico Kolter. 2022. Neural Deep Equilibrium Solvers. In _International Conference on Learning Representations_ .

- Yushi Bai, Jiajie Zhang, Xin Lv, Linzhi Zheng, Siqi Zhu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. 2024. LongWriter: Unleashing 10,000+ Word Generation from Long Context LLMs. _arxiv:2408.07055[cs]_ .

- Andrea Banino, Jan Balaguer, and Charles Blundell. 2021. PonderNet: Learning to Ponder. In _8th ICML Workshop on Automated Machine Learning (AutoML)_ .

- Arpit Bansal, Avi Schwarzschild, Eitan Borgnia, Zeyad Emam, Furong Huang, Micah Goldblum, and Tom Goldstein. 2022. End-to-end Algorithm Synthesis with Recurrent Networks: Extrapolation without Overthinking. In _Advances in Neural Information Processing Systems_ .

- Jay Bear, Adam Prügel-Bennett, and Jonathon Hare. 2024. Rethinking Deep Thinking: Stable Learning of Algorithms using Lipschitz Constraints. _arxiv:2410.23451[cs]_ .

Stas Bekman. 2023. _Machine Learning Engineering Open Book_ . Stasosphere Online Inc.

- Loubna Ben Allal, Anton Lozhkov, Guilherme Penedo, Thomas Wolf, and Leandro von Werra. 2024. SmolLMcorpus.

- Stella Biderman, Hailey Schoelkopf, Quentin Anthony, Herbie Bradley, Kyle O’Brien, Eric Hallahan, Mohammad Aflah Khan, Shivanshu Purohit, USVSN Sai Prashanth, Edward Raff, Aviya Skowron, Lintang Sutawika, and Oskar van der Wal. 2023. Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. _arxiv:2304.01373[cs]_ .

- Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, Anthony DiPofi, Julen Etxaniz, Benjamin Fattori, Jessica Zosa Forde, Charles Foster, Jeffrey Hsu, Mimansa Jaiswal, Wilson Y. Lee, Haonan Li, and 11 others. 2024. Lessons from the Trenches on Reproducible Evaluation of Language Models. _arxiv:2405.14782[cs]_ .

- Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. 2020. Piqa: Reasoning about physical commonsense in natural language. In _Thirty-Fourth AAAI Conference on Artificial Intelligence_ .

- Malik Boudiaf, Romain Mueller, Ismail Ben Ayed, and Luca Bertinetto. 2022. Parameter-Free Online Test-Time Adaptation. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , pages 8344–8353.

Valentino Braitenberg. 1986. _Vehicles: Experiments in Synthetic Psychology_ . MIT press.

- William Brandon, Mayank Mishra, Aniruddha Nrusimha, Rameswar Panda, and Jonathan Ragan Kelly. 2024. Reducing Transformer Key-Value Cache Size with Cross-Layer Attention. _arxiv:2405.12981[cs]_ .

- British Library Labs. 2021. _Digitised Books. c. 1510 - c. 1900. JSONL (OCR Derived Text + Metadata)_ . British Library.

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In _Forty-First International Conference on Machine Learning_ .

character.ai. 2024. Optimizing AI Inference at Character.AI.

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, and 39 others. 2021. Evaluating large language models trained on code. _Preprint_ , arXiv:2107.03374.

- Jeffrey Cheng and Benjamin Van Durme. 2024. Compressed Chain of Thought: Efficient Reasoning Through Dense Representations. _arxiv:2412.13171[cs]_ .

Euirim Choi. 2023. GoodWiki dataset.

François Chollet. 2019. On the Measure of Intelligence. _arxiv:1911.01547[cs]_ .

- Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, and 48 others. 2022. PaLM: Scaling Language Modeling with Pathways. _arXiv:2204.02311 [cs]_ .

- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. 2018. Think you have solved question answering? try arc, the ai2 reasoning challenge. _arXiv:1803.05457v1_ .

- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training Verifiers to Solve Math Word Problems. _arxiv:2110.14168[cs]_ .

Owen Colegrove, Vik Paruchuri, and OpenPhi-Team. 2024. Open-phi/textbooks _·_ Datasets at Hugging Face.

- Róbert Csordás, Kazuki Irie, Jürgen Schmidhuber, Christopher Potts, and Christopher D. Manning. 2024. MoEUT: Mixture-of-Experts Universal Transformers. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_ .

Gautier Dagan. 2024. Bpeasy.

- Gautier Dagan, Gabriel Synnaeve, and Baptiste Rozière. 2024. Getting the most out of your tokenizer for pre-training and domain adaptation. _arxiv:2402.01035[cs]_ .

- Tri Dao. 2023. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. _arxiv:2307.08691[cs]_ .

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. _arxiv:2205.14135[cs]_ .

- DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, and 181 others. 2025. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. _arxiv:2501.12948[cs]_ .

- DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, and 181 others. 2024. DeepSeek-V3 Technical Report. _arxiv:2412.19437[cs]_ .

- Mostafa Dehghani, Stephan Gouws, Oriol Vinyals, Jakob Uszkoreit, and Łukasz Kaiser. 2019. Universal Transformers. _arxiv:1807.03819[cs, stat]_ .

- Yuntian Deng, Yejin Choi, and Stuart Shieber. 2024. From Explicit CoT to Implicit CoT: Learning to Internalize CoT Step by Step. _arxiv:2405.14838[cs]_ .

- Hantian Ding, Zijian Wang, Giovanni Paolini, Varun Kumar, Anoop Deoras, Dan Roth, and Stefano Soatto. 2024. Fewer Truncations Improve Language Modeling. In _Forty-First International Conference on Machine Learning_ .

- Ming Ding, Zhuoyi Yang, Wenyi Hong, Wendi Zheng, Chang Zhou, Da Yin, Junyang Lin, Xu Zou, Zhou Shao, Hongxia Yang, and Jie Tang. 2021. CogView: Mastering Text-to-Image Generation via Transformers. In _Advances in Neural Information Processing Systems_ , volume 34, pages 19822–19835. Curran Associates, Inc.

- Maha Elbayad, Jiatao Gu, Edouard Grave, and Michael Auli. 2019. Depth-Adaptive Transformer. In _International Conference on Learning Representations_ .

- Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, Ahmed A. Aly, Beidi Chen, and Carole-Jean Wu. 2024. LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding. _arxiv:2404.16710[cs]_ .

- Katie Everett, Lechao Xiao, Mitchell Wortsman, Alexander A. Alemi, Roman Novak, Peter J. Liu, Izzeddin Gur, Jascha Sohl-Dickstein, Leslie Pack Kaelbling, Jaehoon Lee, and Jeffrey Pennington. 2024. Scaling Exponents Across Parameterizations and Optimizers. _arxiv:2407.05872[cs]_ .

- Angela Fan, Edouard Grave, and Armand Joulin. 2019. Reducing Transformer Depth on Demand with Structured Dropout. _arxiv:1909.11556[cs, stat]_ .

- Angela Fan, Thibaut Lavril, Edouard Grave, Armand Joulin, and Sainbayar Sukhbaatar. 2021. Addressing Some Limitations of Transformers with Feedback Memory. _arxiv:2002.09402[cs, stat]_ .

- Ying Fan, Yilun Du, Kannan Ramchandran, and Kangwook Lee. 2025. Looped Transformers for Length Generalization. In _The Thirteenth International Conference on Learning Representations_ .

- William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. _arxiv:2101.03961[cs]_ .

- Xidong Feng, Yicheng Luo, Ziyan Wang, Hongrui Tang, Mengyue Yang, Kun Shao, David Mguni, Yali Du, and Jun Wang. 2023. ChessGPT: Bridging Policy Learning and Language Modeling. _Advances in Neural Information Processing Systems_ , 36:7216–7262.

Sebastian Gabarain. 2024. Locutusque/hercules-v5.0 _·_ Datasets at Hugging Face.

- Khashayar Gatmiry, Nikunj Saunshi, Sashank J. Reddi, Stefanie Jegelka, and Sanjiv Kumar. 2024. Can Looped Transformers Learn to Implement Multi-step Gradient Descent for In-context Learning?

- Jonas Geiping and Tom Goldstein. 2023. Cramming: Training a Language Model on a single GPU in one day. In _Proceedings of the 40th International Conference on Machine Learning_ , pages 11117–11143. PMLR.

- Zhengyang Geng, Xin-Yu Zhang, Shaojie Bai, Yisen Wang, and Zhouchen Lin. 2021. On Training Implicit Models. In _Advances in Neural Information Processing Systems_ , volume 34, pages 24247–24260. Curran Associates, Inc.

- F.A. Gers and J. Schmidhuber. 2000. Recurrent nets that time and count. In _Proceedings of the IEEE-INNS-ENNS International Joint Conference on Neural Networks. IJCNN 2000. Neural Computing: New Challenges and Perspectives for the New Millennium_ , volume 3, pages 189–194 vol.3.

- Angeliki Giannou, Shashank Rajput, Jy-Yong Sohn, Kangwook Lee, Jason D. Lee, and Dimitris Papailiopoulos. 2023. Looped Transformers as Programmable Computers. In _Proceedings of the 40th International Conference on Machine Learning_ , pages 11398–11442. PMLR.

Jonas Golde, Patrick Haller, Fabio Barth, and Alan Akbik. 2025. MastermindEval: A Simple But Scalable Reasoning Benchmark. _arxiv:2503.05891[cs]_ .

- Priya Goyal, Piotr Dollár, Ross Girshick, Pieter Noordhuis, Lukasz Wesolowski, Aapo Kyrola, Andrew Tulloch, Yangqing Jia, and Kaiming He. 2018. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. _arxiv:1706.02677[cs]_ .

Alex Graves. 2017. Adaptive Computation Time for Recurrent Neural Networks. _arxiv:1603.08983[cs]_ .

Alex Graves, Greg Wayne, and Ivo Danihelka. 2014. Neural Turing Machines. _arxiv:1410.5401[cs]_ .

- Dirk Groeneveld, Iz Beltagy, Pete Walsh, Akshita Bhagia, Rodney Kinney, Oyvind Tafjord, Ananya Harsh Jha, Hamish Ivison, Ian Magnusson, Yizhong Wang, Shane Arora, David Atkinson, Russell Authur, Khyathi Raghavi Chandu, Arman Cohan, Jennifer Dumas, Yanai Elazar, Yuling Gu, Jack Hessel, and 24 others. 2024. OLMo: Accelerating the Science of Language Models. _arxiv:2402.00838[cs]_ .

- Alexander Hägele, Elie Bakouch, Atli Kosson, Loubna Ben Allal, Leandro Von Werra, and Martin Jaggi. 2024. Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations. In _Workshop on Efficient Systems for Foundation Models II @ ICML2024_ .

- Shibo Hao, Sainbayar Sukhbaatar, DiJia Su, Xian Li, Zhiting Hu, Jason Weston, and Yuandong Tian. 2024. Training Large Language Models to Reason in a Continuous Latent Space. _arxiv:2412.06769[cs]_ .

- Zexue He, Leonid Karlinsky, Donghyun Kim, Julian McAuley, Dmitry Krotov, and Rogerio Feris. 2024. CAMELoT: Towards Large Language Models with Training-Free Consolidated Associative Memory. _arxiv:2402.13449[cs]_ .

- Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021a. Measuring massive multitask language understanding. _Proceedings of the International Conference on Learning Representations (ICLR)_ .

- Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021b. Measuring Massive Multitask Language Understanding. In _International Conference on Learning Representations_ .

- J J Hopfield. 1982. Neural networks and physical systems with emergent collective computational abilities. _Proceedings of the National Academy of Sciences of the United States of America_ , 79(8):2554–2558.

- Jiewen Hu, Thomas Zhu, and Sean Welleck. 2024. miniCTX: Neural Theorem Proving with (Long-)Contexts. _arxiv:2408.03350[cs]_ .

- Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, and Andrew Gordon Wilson. 2018. Averaging weights leads to wider optima and better generalization: 34th Conference on Uncertainty in Artificial Intelligence 2018, UAI 2018. _34th Conference on Uncertainty in Artificial Intelligence 2018, UAI 2018_ , pages 876–885.

Albert Q. Jiang, Wenda Li, and Mateja Jamnik. 2023. Multilingual Mathematical Autoformalization. _arxiv:2311.03755[cs]_ .

Matt Gardner Johannes Welbl, Nelson F. Liu. 2017. Crowdsourcing multiple choice science questions.

- Jean Kaddour. 2022. Stop Wasting My Time! Saving Days of ImageNet and BERT Training with Latest Weight Averaging. _arxiv:2209.14981[cs, stat]_ .

- Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. 2020. Scaling Laws for Neural Language Models. _arxiv:2001.08361[cs, stat]_ .

- Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. 2020. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. In _Proceedings of the 37th International Conference on Machine Learning_ , pages 5156–5165. PMLR.

Matthew Kenney. 2024. ArXivDLInstruct.

- Seungone Kim, Juyoung Suk, Shayne Longpre, Bill Yuchen Lin, Jamin Shin, Sean Welleck, Graham Neubig, Moontae Lee, Kyungjae Lee, and Minjoon Seo. 2024. Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pages 4334–4353, Miami, Florida, USA. Association for Computational Linguistics.

- Diederik P. Kingma and Jimmy Ba. 2015. Adam: A Method for Stochastic Optimization. In _International Conference on Learning Representations (ICLR)_ , San Diego.

Wojciech Kry´sci´nski, Nazneen Rajani, Divyansh Agarwal, Caiming Xiong, and Dragomir Radev. 2022. BookSum: A Collection of Datasets for Long-form Narrative Summarization. _arxiv:2105.08209[cs]_ .

- Xin Lai, Zhuotao Tian, Yukang Chen, Senqiao Yang, Xiangru Peng, and Jiaya Jia. 2024. Step-DPO: Step-wise Preference Optimization for Long-chain Reasoning of LLMs. _arxiv:2406.18629[cs]_ .

- Zhenzhong Lan, Mingda Chen, Sebastian Goodman, Kevin Gimpel, Piyush Sharma, and Radu Soricut. 2019. ALBERT: A Lite BERT for Self-supervised Learning of Language Representations. In _International Conference on Learning Representations_ .

- Yann LeCun. 2022. A Path Towards Autonomous Machine Intelligence. _Preprint_ , Version 0.9.2:62.

- Yann LeCun and Fu Jie Huang. 2005. Loss functions for discriminative training of energy-based models. In _AISTATS 2005 - Proceedings of the 10th International Workshop on Artificial Intelligence and Statistics_ , pages 206–213.

- Jason Lee, Elman Mansimov, and Kyunghyun Cho. 2018. Deterministic Non-Autoregressive Neural Sequence Modeling by Iterative Refinement. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_ , pages 1173–1182, Brussels, Belgium. Association for Computational Linguistics.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In _Proceedings of the 40th International Conference on Machine Learning_ , pages 19274–19286. PMLR.

- Yoav Levine, Noam Wies, Or Sharir, Hofit Bata, and Amnon Shashua. 2021. The Depth-to-Width Interplay in Self-Attention. _arxiv:2006.12467[cs, stat]_ .

- Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy GurAri, and Vedant Misra. 2022. Solving quantitative reasoning problems with language models. _Preprint_ , arXiv:2206.14858.

- Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, Qian Liu, Evgenii Zheltonozhskii, Terry Yue Zhuo, Thomas Wang, Olivier Dehaene, Joel Lamy-Poirier, Joao Monteiro, Nicolas Gontier, Ming-Ho Yee, and 39 others. 2023. StarCoder: May the source be with you! _Transactions on Machine Learning Research_ .

- Yujia Li, Felix Gimeno, Pushmeet Kohli, and Oriol Vinyals. 2020. Strong Generalization and Efficiency in Neural Programs. _arxiv:2007.03629[cs]_ .

- Omkar Pangarkar Liping Tang, Nikhil Ranjan. 2024. TxT360: A top-quality LLM pre-training dataset requires the perfect blend.

- Hao Liu, Matei Zaharia, and Pieter Abbeel. 2023a. Ring attention with blockwise transformers for near-infinite context. _arXiv preprint arXiv:2310.01889_ .

- Luyang Liu, Jonas Pfeiffer, Jiaxing Wu, Jun Xie, and Arthur Szlam. 2024. Deliberation in Latent Space via Differentiable Cache Augmentation. _arxiv:2412.17747[cs]_ .

- Xiao Liu, Hanyu Lai, Hao Yu, Yifan Xu, Aohan Zeng, Zhengxiao Du, Peng Zhang, Yuxiao Dong, and Jie Tang. 2023b. WebGLM: Towards An Efficient Web-Enhanced Question Answering System with Human Preferences. In _Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_ , KDD ’23, pages 4549–4560, New York, NY, USA. Association for Computing Machinery.

- Zhengzhong Liu, Aurick Qiao, Willie Neiswanger, Hongyi Wang, Bowen Tan, Tianhua Tao, Junbo Li, Yuqi Wang, Suqi Sun, Omkar Pangarkar, Richard Fan, Yi Gu, Victor Miller, Yonghao Zhuang, Guowei He, Haonan Li, Fajri Koto, Liping Tang, Nikhil Ranjan, and 9 others. 2023c. LLM360: Towards fully transparent open-source LLMs.

- Ilya Loshchilov and Frank Hutter. 2017. Decoupled Weight Decay Regularization. _arXiv:1711.05101 [cs, math]_ .

- Anton Lozhkov, Raymond Li, Loubna Ben Allal, Federico Cassano, Joel Lamy-Poirier, Nouamane Tazi, Ao Tang, Dmytro Pykhtar, Jiawei Liu, Yuxiang Wei, Tianyang Liu, Max Tian, Denis Kocetkov, Arthur Zucker, Younes Belkada, Zijian Wang, Qian Liu, Dmitry Abulkhanov, Indraneil Paul, and 47 others. 2024. StarCoder 2 and The Stack v2: The Next Generation.

- Zimu Lu, Aojun Zhou, Ke Wang, Houxing Ren, Weikang Shi, Junting Pan, Mingjie Zhan, and Hongsheng Li. 2024. MathCoder2: Better Math Reasoning from Continued Pretraining on Model-translated Mathematical Code. _arxiv:2410.08196[cs]_ .

- Sebastian Majstorovic. 2024. Selected Digitized Books | The Library of Congress.

- Larisa Markeeva, Sean McLeish, Borja Ibarz, Wilfried Bounsi, Olga Kozlova, Alex Vitvitskyi, Charles Blundell, Tom Goldstein, Avi Schwarzschild, and Petar Veliˇckovi´c. 2024. The CLRS-Text Algorithmic Reasoning Language Benchmark. _arxiv:2406.04229[cs]_ .

- Mrinal Mathur, Barak A. Pearlmutter, and Sergey M. Plis. 2024. MIND over Body: Adaptive Thinking using Dynamic Computation. In _The Thirteenth International Conference on Learning Representations_ .

- Sean Michael McLeish, Arpit Bansal, Alex Stein, Neel Jain, John Kirchenbauer, Brian R. Bartoldson, Bhavya Kailkhura, Abhinav Bhatele, Jonas Geiping, Avi Schwarzschild, and Tom Goldstein. 2024. Transformers Can Do Arithmetic with the Right Embeddings. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_ .

- William Merrill, Ashish Sabharwal, and Noah A. Smith. 2022. Saturated Transformers are Constant-Depth Threshold Circuits. _Transactions of the Association for Computational Linguistics_ , 10:843–856.

- Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. 2018. Can a suit of armor conduct electricity? a new dataset for open book question answering. In _EMNLP_ .

- Tomáš Mikolov, Stefan Kombrink, Lukáš Burget, Jan Cernocký, and Sanjeev Khudanpur. 2011.[ˇ] Extensions of recurrent neural network language model. In _2011 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_ , pages 5528–5531.

- Takeru Miyato, Sindy Löwe, Andreas Geiger, and Max Welling. 2024. Artificial Kuramoto Oscillatory Neurons. In _The Thirteenth International Conference on Learning Representations_ , Singapore.

Ryan Moulton. 2023. The Many Ways that Digital Minds Can Know.

Niklas Muennighoff, Qian Liu, Armel Zebaze, Qinkai Zheng, Binyuan Hui, Terry Yue Zhuo, Swayam Singh, Xiangru Tang, Leandro von Werra, and Shayne Longpre. 2024. OctoPack: Instruction Tuning Code Large Language Models. _arxiv:2308.07124[cs]_ .

Nam Pham. 2023. Tiny-textbooks (Revision 14de7ba).

Nam Pham. 2024. Tiny-strange-textbooks (Revision 6f304f1).

Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, and Jacob Steinhardt. 2022. Progress measures for grokking via mechanistic interpretability. In _The Eleventh International Conference on Learning Representations_ .

- Lorenzo Noci, Sotiris Anagnostidis, Luca Biggio, Antonio Orvieto, Sidak Pal Singh, and Aurelien Lucchi. 2022. Signal Propagation in Transformers: Theoretical Perspectives and the Role of Rank Collapse. In _Advances in Neural Information Processing Systems_ .

- OpenAI. 2024. New reasoning models: Openai o1-preview and o1-mini. `https://openai.com/research/ o1-preview-and-o1-mini` .

- Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, and Ryan Lowe. 2022. Training language models to follow instructions with human feedback. _arxiv:2203.02155[cs]_ .

- Keiran Paster, Marco Dos Santos, Zhangir Azerbayev, and Jimmy Ba. 2023. OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text. In _The Twelfth International Conference on Learning Representations_ .

- Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, and Ilya Sutskever. 2019. Language Models are Unsupervised Multitask Learners. _OpenAI_ , page 24.

- Jack W. Rae, Anna Potapenko, Siddhant M. Jayakumar, and Timothy P. Lillicrap. 2019. Compressive Transformers for Long-Range Sequence Modelling. _arxiv:1911.05507[cs]_ .

- Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. 2020. ZeRO: Memory optimizations Toward Training Trillion Parameter Models. In _SC20: International Conference for High Performance Computing, Networking, Storage and Analysis_ , pages 1–16.

- Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. 2022. High-Resolution Image Synthesis With Latent Diffusion Models. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , pages 10684–10695.

- Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. 2021. WinoGrande: An adversarial winograd schema challenge at scale. _Commun. ACM_ , 64(9):99–106.

- Victor Sanh, Albert Webson, Colin Raffel, Stephen Bach, Lintang Sutawika, Zaid Alyafeai, Antoine Chaffin, Arnaud Stiegler, Arun Raja, Manan Dey, M. Saiful Bari, Canwen Xu, Urmish Thakker, Shanya Sharma Sharma, Eliza Szczechla, Taewoon Kim, Gunjan Chhablani, Nihal Nayak, Debajyoti Datta, and 21 others. 2021. Multitask Prompted Training Enables Zero-Shot Task Generalization. In _International Conference on Learning Representations_ .

- Sunny Sanyal, Atula Tejaswi Neerkaje, Jean Kaddour, Abhishek Kumar, and sujay sanghavi. 2024. Early weight averaging meets high learning rates for LLM pre-training. In _First Conference on Language Modeling_ .

- Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, and Sashank J. Reddi. 2024. Understanding Reasoning With Looped Model. In _The Thirteenth International Conference on Learning Representations_ .

- Juergen Schmidhuber. 2012. Self-Delimiting Neural Networks. _arxiv:1210.0118[cs]_ .

- Mark Schöne, Babak Rahmani, Heiner Kremer, Fabian Falck, Hitesh Ballani, and Jannes Gladrow. 2025. Implicit Language Models are RNNs: Balancing Parallelization and Expressivity. _arxiv:2502.07827[cs]_ .

- Tal Schuster, Adam Fisch, Jai Gupta, Mostafa Dehghani, Dara Bahri, Vinh Q. Tran, Yi Tay, and Donald Metzler. 2022. Confident Adaptive Language Modeling. In _Advances in Neural Information Processing Systems_ .

- Avi Schwarzschild. 2023. _Deep Thinking Systems: Logical Extrapolation with Recurrent Neural Networks_ . Ph.D. thesis, University of Maryland, College Park, College Park.

- Avi Schwarzschild, Eitan Borgnia, Arjun Gupta, Arpit Bansal, Zeyad Emam, Furong Huang, Micah Goldblum, and Tom Goldstein. 2021a. Datasets for Studying Generalization from Easy to Hard Examples. _arxiv:2108.06011[cs]_ .

- Avi Schwarzschild, Eitan Borgnia, Arjun Gupta, Furong Huang, Uzi Vishkin, Micah Goldblum, and Tom Goldstein. 2021b. Can You Learn an Algorithm? Generalizing from Easy to Hard Problems with Recurrent Networks. In _Advances in Neural Information Processing Systems_ , volume 34, pages 6695–6706. Curran Associates, Inc.

- Avi Schwarzschild, Sean Michael McLeish, Arpit Bansal, Gabriel Diaz, Alex Stein, Aakash Chandnani, Aniruddha Saha, Richard Baraniuk, Long Tran-Thanh, Jonas Geiping, and Tom Goldstein. 2023. Algorithm Design for Learned Algorithms.

- Rico Sennrich, Barry Haddow, and Alexandra Birch. 2016. Neural Machine Translation of Rare Words with Subword Units. In _Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 1715–1725, Berlin, Germany. Association for Computational Linguistics.

- Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, and 1 others. 2024. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. _arXiv preprint arXiv:2402.03300_ .

- Noam Shazeer. 2020. GLU Variants Improve Transformer. _arxiv:2002.05202[cs]_ .

- Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. _arxiv:1701.06538[cs]_ .

- Siddharth Singh and Abhinav Bhatele. 2022. AxoNN: An asynchronous, message-driven parallel framework for extreme-scale deep learning. In _2022 IEEE International Parallel and Distributed Processing Symposium (IPDPS)_ , pages 606–616.

- Siddharth Singh, Prajwal Singhania, Aditya Ranjan, John Kirchenbauer, Jonas Geiping, Yuxin Wen, Neel Jain, Abhimanyu Hans, Manli Shu, Aditya Tomar, Tom Goldstein, and Abhinav Bhatele. 2024. Democratizing AI: Open-source Scalable LLM Training on GPU-based Supercomputers. In _2024 SC24: International Conference for High Performance Computing, Networking, Storage and Analysis SC_ , pages 36–49. IEEE Computer Society.

- Daria Soboleva, Faisal Al-Khateeb, Joel Hestness, Nolan Dey, Robert Myers, and Jacob Robert Steeves. 2023. SlimPajama: A 627B token cleaned and deduplicated version of RedPajama.

- Luca Soldaini, Rodney Kinney, Akshita Bhagia, Dustin Schwenk, David Atkinson, Russell Authur, Ben Bogin, Khyathi Chandu, Jennifer Dumas, Yanai Elazar, Valentin Hofmann, Ananya Jha, Sachin Kumar, Li Lucy, Xinxi Lyu, Nathan Lambert, Ian Magnusson, Jacob Morrison, Niklas Muennighoff, and 17 others. 2024. Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 15725–15788, Bangkok, Thailand. Association for Computational Linguistics.

- Yang Song and Stefano Ermon. 2019. Generative Modeling by Estimating Gradients of the Data Distribution. _arXiv:1907.05600 [cs, stat]_ .

- Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. 2021. RoFormer: Enhanced Transformer with Rotary Position Embedding. _arxiv:2104.09864 [cs]_ .

- Sainbayar Sukhbaatar, Edouard Grave, Guillaume Lample, Herve Jegou, and Armand Joulin. 2019. Augmenting Self-attention with Persistent Memory. _arxiv:1907.01470[cs, stat]_ .

- Yu Sun, Xiaolong Wang, Zhuang Liu, John Miller, Alexei Efros, and Moritz Hardt. 2020. Test-Time Training with Self-Supervision for Generalization under Distribution Shifts. In _Proceedings of the 37th International Conference on Machine Learning_ , pages 9229–9248. PMLR.

- Ilya Sutskever, Geoffrey E Hinton, and Graham W Taylor. 2008. The Recurrent Temporal Restricted Boltzmann Machine. In _Advances in Neural Information Processing Systems_ , volume 21. Curran Associates, Inc.

- Mirac Suzgun, Sebastian Gehrmann, Yonatan Belinkov, and Stuart M. Shieber. 2019. Memory-Augmented Recurrent Neural Networks Can Learn Generalized Dyck Languages. _arxiv:1911.03329[cs]_ .

- Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. 2022. Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them. _arxiv:2210.09261[cs]_ .

- Sho Takase and Shun Kiyono. 2023. Lessons on Parameter Sharing across Layers in Transformers. _arxiv:2104.06022[cs]_ .

- Sho Takase, Shun Kiyono, Sosuke Kobayashi, and Jun Suzuki. 2024. Spike No More: Stabilizing the Pre-training of Large Language Models. _arxiv:2312.16903[cs]_ .

- Shawn Tan, Yikang Shen, Zhenfang Chen, Aaron Courville, and Chuang Gan. 2023. Sparse Universal Transformer. _arxiv:2310.07096[cs]_ .

- Team Gemma, Morgane Riviere, Shreya Pathak, Pier Giuseppe Sessa, Cassidy Hardin, Surya Bhupatiraju, Léonard Hussenot, Thomas Mesnard, Bobak Shahriari, Alexandre Ramé, Johan Ferret, Peter Liu, Pouya Tafti, Abe Friesen, Michelle Casbon, Sabela Ramos, Ravin Kumar, Charline Le Lan, Sammy Jerome, and 179 others. 2024. Gemma 2: Improving Open Language Models at a Practical Size. _arxiv:2408.00118[cs]_ .

- Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bhagia, Yuling Gu, Shengyi Huang, Matt Jordan, Nathan Lambert, Dustin Schwenk, Oyvind Tafjord, Taira Anderson, David Atkinson, Faeze Brahman, Christopher Clark, Pradeep Dasigi, Nouha Dziri, and 21 others. 2025. 2 OLMo 2 Furious. _arxiv:2501.00656[cs]_ .

TogetherAI. 2023. Llama-2-7B-32K-Instruct — and fine-tuning for Llama-2 models with Together API.

- Shubham Toshniwal, Wei Du, Ivan Moshkov, Branislav Kisacanin, Alexan Ayrapetyan, and Igor Gitman. 2024a. OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data. _arxiv:2410.01560[cs]_ .

- Shubham Toshniwal, Ivan Moshkov, Sean Narenthiran, Daria Gitman, Fei Jia, and Igor Gitman. 2024b. OpenMathInstruct-1: A 1.8 Million Math Instruction Tuning Dataset. In _The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. 2017. Attention Is All You Need. _arXiv:1706.03762 [cs]_ .

- Zengzhi Wang, Xuefeng Li, Rui Xia, and Pengfei Liu. 2024a. MathPile: A Billion-Token-Scale Pretraining Corpus for Math. In _The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .

- Zhilin Wang, Yi Dong, Olivier Delalleau, Jiaqi Zeng, Gerald Shen, Daniel Egert, Jimmy J. Zhang, Makesh Narsimhan Sreedhar, and Oleksii Kuchaiev. 2024b. HelpSteer2: Open-source dataset for training top-performing reward models. _arxiv:2406.08673[cs]_ .

- Alex Warstadt, Alicia Parrish, Haokun Liu, Anhad Mohananey, Wei Peng, Sheng-Fu Wang, and Samuel R. Bowman. 2020. BLiMP: The Benchmark of Linguistic Minimal Pairs for English. _Transactions of the Association for Computational Linguistics_ , 8:377–392.

- Maurice Weber, Daniel Y. Fu, Quentin Gregory Anthony, Yonatan Oren, Shane Adams, Anton Alexandrov, Xiaozhong Lyu, Huu Nguyen, Xiaozhe Yao, Virginia Adams, Ben Athiwaratkun, Rahul Chalamala, Kezhen Chen, Max Ryabinin, Tri Dao, Percy Liang, Christopher Re, Irina Rish, and Ce Zhang. 2024. RedPajama: An Open Dataset for Training Large Language Models. In _The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .

- Ronald J. Williams and Jing Peng. 1990. An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories. _Neural Computation_ , 2(4):490–501.

- Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, Ari Morcos, Ali Farhadi, and Ludwig Schmidt. 2023a. Stable and low-precision training for large-scale vision-language models. _Advances in Neural Information Processing Systems_ , 36:10271–10298.

- Mitchell Wortsman, Tim Dettmers, Luke Zettlemoyer, Ari S. Morcos, Ali Farhadi, and Ludwig Schmidt. 2023b. Stable and low-precision training for large-scale vision-language models. In _Thirty-Seventh Conference on Neural Information Processing Systems_ .

- Mengshiou Wu and Mark Stock. 2024. Enhancing PyTorch Performance on Frontier with the RCCL OFI-Plugin.

- Yuhuai Wu, Markus Norman Rabe, DeLesley Hutchins, and Christian Szegedy. 2022. Memorizing Transformers. In _International Conference on Learning Representations_ .

- Zijian Wu, Jiayu Wang, Dahua Lin, and Kai Chen. 2024. LEAN-GitHub: Compiling GitHub LEAN repositories for a versatile LEAN prover. _arxiv:2407.17227[cs]_ .

- Zhangchen Xu, Fengqing Jiang, Luyao Niu, Yuntian Deng, Radha Poovendran, Yejin Choi, and Bill Yuchen Lin. 2024. Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing. _arxiv:2406.08464[cs]_ .

- Kaiyu Yang, Aidan M. Swope, Alex Gu, Rahul Chalamala, Peiyang Song, Shixing Yu, Saad Godil, Ryan Prenger, and Anima Anandkumar. 2023. LeanDojo: Theorem Proving with Retrieval-Augmented Language Models. In _Thirty-Seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .

- Liu Yang, Kangwook Lee, Robert D. Nowak, and Dimitris Papailiopoulos. 2024a. Looped Transformers are Better at Learning Learning Algorithms. In _The Twelfth International Conference on Learning Representations_ .

- Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. 2024b. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_ .

- Huaiyuan Ying, Zijian Wu, Yihan Geng, Jiayu Wang, Dahua Lin, and Kai Chen. 2024. Lean Workbook: A large-scale Lean problem set formalized from natural language math problems. In _The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track_ .

- Longhui Yu, Weisen Jiang, Han Shi, Jincheng Yu, Zhengying Liu, Yu Zhang, James Kwok, Zhenguo Li, Adrian Weller, and Weiyang Liu. 2023. MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models. In _The Twelfth International Conference on Learning Representations_ .

- Pedram Zamirai, Jian Zhang, Christopher R. Aberger, and Christopher De Sa. 2021. Revisiting BFloat16 Training. _arxiv:2010.06192[cs, stat]_ .

- Eric Zelikman, Georges Harik, Yijia Shao, Varuna Jayasiri, Nick Haber, and Noah D. Goodman. 2024. QuietSTaR: Language Models Can Teach Themselves to Think Before Speaking. _arxiv:2403.09629[cs]_ .

- Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. 2019. Hellaswag: Can a machine really finish your sentence? In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_ .

- Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. 2022. Scaling Vision Transformers. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_ , pages 12104–12113.

- Biao Zhang and Rico Sennrich. 2019. Root Mean Square Layer Normalization. In _Advances in Neural Information Processing Systems_ , volume 32. Curran Associates, Inc.

- Ge Zhang, Scott Qu, Jiaheng Liu, Chenchen Zhang, Chenghua Lin, Chou Leuang Yu, Danny Pan, Esther Cheng, Jie Liu, Qunshu Lin, Raven Yuan, Tuney Zheng, Wei Pang, Xinrun Du, Yiming Liang, Yinghao Ma, Yizhi Li, Ziyang Ma, Bill Lin, and 26 others. 2024a. MAP-Neo: Highly Capable and Transparent Bilingual Large Language Model Series. _arxiv:2405.19327[cs]_ .

- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. 2024b. Draft& Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 11263–11282, Bangkok, Thailand. Association for Computational Linguistics.

- Yifan Zhang, Yifan Luo, Yang Yuan, and Andrew C. Yao. 2024c. Autonomous Data Selection with Language Models for Mathematical Texts. In _ICLR 2024 Workshop on Navigating and Addressing Data Problems for Foundation Models_ .

- Tianyu Zheng, Ge Zhang, Tianhao Shen, Xueling Liu, Bill Yuchen Lin, Jie Fu, Wenhu Chen, and Xiang Yue. 2024. OpenCodeInterpreter: Integrating Code Generation with Execution and Refinement. In _Findings of the Association for Computational Linguistics: ACL 2024_ , pages 12834–12859, Bangkok, Thailand. Association for Computational Linguistics.

- Fan Zhou, Zengzhi Wang, Qian Liu, Junlong Li, and Pengfei Liu. 2024. Programming Every Example: Lifting Pre-training Data Quality like Experts at Scale. _arxiv:2409.17115[cs]_ .

- Terry Yue Zhuo, Minh Chien Vu, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen Gong, Thong Hoang, Armel Randy Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, and 14 others. 2024. BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions.

## NeurIPS Paper Checklist

## 1. **Claims**

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: We aim to set out to show that recurrent depth architectures can scale, which we show in the main set of experiments. We make no theoretical claims in the introduction, refering to prior theoretical work on recurrent models where appropriate. Our aspirational goals with this line of work are discussed in a separate motivation section titled “Why train models with recurrent depth”.

Guidelines:

- The answer NA means that the abstract and introduction do not include the claims made in the paper.

- The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A No or NA answer to this question will not be perceived well by the reviewers.

- The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.

- It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

## 2. **Limitations**

Question: Does the paper discuss the limitations of the work performed by the authors? Answer: [Yes]

Justification: See Section "Limitations and Conclusions" Guidelines:

   - The answer NA means that the paper has no limitation while the answer No means that the paper has limitations, but those are not discussed in the paper.

   - The authors are encouraged to create a separate "Limitations" section in their paper.

   - The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.

   - The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.

   - The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.

   - The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.

   - If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.

   - While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

3. **Theory assumptions and proofs**

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [NA]

Justification: We discuss prior theoretical work, but make no additional theoretical contributions in this work.

Guidelines:

- The answer NA means that the paper does not include theoretical results.

- All the theorems, formulas, and proofs in the paper should be numbered and crossreferenced.

- All assumptions should be clearly stated or referenced in the statement of any theorems.

- The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.

- Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.

- Theorems and Lemmas that the proof relies upon should be properly referenced.

## 4. **Experimental result reproducibility**

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)? Answer: [Yes]

Justification: We provide an extensive appendix that comprehensively describes our training run, data mix and setup. Together with our provided code, this allows for a perfect reproduction of our training run (albeit given sufficient compute).

Guidelines:

- The answer NA means that the paper does not include experiments.

- If the paper includes experiments, a No answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.

- If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.

- Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.

- While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

- (a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

- (b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

- (c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

- (d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in

some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

## 5. **Open access to data and code**

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: We provide our code with the supplementary material, which also includes the data processing scripts. We will also publish the processed training dataset and final model to ease reproduction and analysis.

Guidelines:

- The answer NA means that paper does not include experiments requiring code.

- Please see the NeurIPS code and data submission guidelines ( `https://nips.cc/pu blic/guides/CodeSubmissionPolicy` ) for more details.

- While we encourage the release of code and data, we understand that this might not be possible, so “No” is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).

- The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines ( `https: //nips.cc/public/guides/CodeSubmissionPolicy` ) for more details.

- The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.

- The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.

- At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).

- Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

## 6. **Experimental setting/details**

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer, etc.) necessary to understand the results?

Answer: [Yes]

Justification: Yes, see appendix section "Training a large-scale recurrent-depth Language Model".

Guidelines:

- The answer NA means that the paper does not include experiments.

- The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.

- The full details can be provided either with the code, in appendix, or as supplemental material.

## 7. **Experiment statistical significance**

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [Yes]

Justification: We provide error bars for our evaluation results where appropriate, such as in Figure 1 (left).

Guidelines:

- The answer NA means that the paper does not include experiments.

- The authors should answer "Yes" if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.

- The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).

- The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)

- The assumptions made should be given (e.g., Normally distributed errors).

- It should be clear whether the error bar is the standard deviation or the standard error of the mean.

- It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.

- For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g. negative error rates).

- If error bars are reported in tables or plots, The authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

## 8. **Experiments compute resources**

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: Yes, see appendix section C.2 and C.3. We train on 4096 AMD MI-250X GPUs for about 10 days.

Guidelines:

- The answer NA means that the paper does not include experiments.

- The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.

- The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.

- The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

## 9. **Code of ethics**

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics `https://neurips.cc/public/EthicsGuidelines` ?

Answer: [Yes]

Justification: Yes.

Guidelines:

- The answer NA means that the authors have not reviewed the NeurIPS Code of Ethics.

- If the authors answer No, they should explain the special circumstances that require a deviation from the Code of Ethics.

- The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

## 10. **Broader impacts**

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [Yes]

Justification: Yes, see Appendix Section A, "Potential Implications of this Work".

Guidelines:

- The answer NA means that there is no societal impact of the work performed.

- If the authors answer NA or No, they should explain why their work has no societal impact or why the paper does not address societal impact.

- Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.

- The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.

- The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.

- If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

## 11. **Safeguards**

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pretrained language models, image generators, or scraped datasets)?

Answer: [No]

Justification: We consider the risk for misuse with the language model pretrained in this work to be small, given the amount of training compute. All data used in this work is publicly available at Hugging Face, and we believe this work does not lead to additional risks attached to this data.

Guidelines:

- The answer NA means that the paper poses no such risks.

- Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.

- Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.

- We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

## 12. **Licenses for existing assets**

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: Please refer to the tables detailing all data sources, their owners, and their licenses in Table 11 and Table 12.

Guidelines:

- The answer NA means that the paper does not use existing assets.

- The authors should cite the original paper that produced the code package or dataset.

- The authors should state which version of the asset is used and, if possible, include a URL.

- The name of the license (e.g., CC-BY 4.0) should be included for each asset.

- For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.

- If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, `paperswithcode.com/datasets` has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.

- For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.

- If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

## 13. **New assets**

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [Yes]

Justification: The code submission Readme explains how to use the provided code. Guidelines:

- The answer NA means that the paper does not release new assets.

- Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.

- The paper should discuss whether and how consent was obtained from people whose asset is used.

- At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

## 14. **Crowdsourcing and research with human subjects**

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [NA]

Justification: This paper does not involve human subject studies.

Guidelines:

   - The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

   - Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.

   - According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

15. **Institutional review board (IRB) approvals or equivalent for research with human subjects**

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [NA]

Justification: This paper does not involve human subject studies.

Guidelines:

- The answer NA means that the paper does not involve crowdsourcing nor research with human subjects.

- Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.

- We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.

- For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

## 16. **Declaration of LLM usage**

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigorousness, or originality of the research, declaration is not required.

Answer: [NA] .

Justification: Only very limited LLM use overall.

Guidelines:

- The answer NA means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.

- Please refer to our LLM policy ( `https://neurips.cc/Conferences/2025/LLM` ) for what should or should not be described.

## Appendix Overview

- Appendix A: Broader Impact

- Appendix B: Future Work

- Appendix C: Training a large-scale recurrent-depth Language Model

   - Appendix C.1: Training Setup

      - [Pretraining Data]

      - [Tokenization and Packing Details]

      - [Architecture and Initialization]

      - [Locked-Step Sampling]

      - [Optimizer and Learning Rate Schedule]

   - Appendix C.2: Compute Setup and Hardware

      - [Device Speed and Parallelization Strategy]

   - Appendix C.3: Importance of Norms and Initializations at Scale

   - Appendix C.4: Additional Implementation Details

- Appendix D: Additional Evaluations and Benchmark Instructions

   - Appendix D.1: Benchmarking Settings

   - Appendix D.2: Recurrence Scaling by Tasks

   - Appendix D.3: Recurrence and Context

   - Appendix D.3: Comparison to Open-Weight Models

   - Appendix D.5: Regarding KV-cache Misses in Token-Adaptive Early Exits

   - Appendix D.6: Zero-Shot Continuous Chain-of-Thought

   - Appendix D.7: Saturation Evaluation

   - Appendix D.8: Model Stability at Arbitrary Depths

   - Appendix D.9: Inference Speed Benchmark

- Appendix E: Latent Space Visualizations

- Appendix F: Pretraining Data

## A Broader Impact

This work describes a novel architecture and training objective for language modeling with promising performance, especially on tasks that require the model to reason. The test-time scaling approach described in this work is complementary to other scaling approaches, namely via model parameters, and via test-time chain-of-thought, and similar concerns regarding costs and model capabilities apply. The architecture we propose is naturally smaller than models scaled by parameter scaling, and this may have broader benefits for the local deployment of these models with commodity chips. Finally, while we argue that moving the reasoning capabilities of the model into the high-dimensional, continuous latent space of the recurrence is beneficial in terms of capabilities, we note that there is concern that this comes with costs in model oversight in comparison to verbalized chains of thought, that are currently still human-readable. We provide initial results in Section 6 showing that the high-dimensional state trajectories of our models can be analyzed and some of their mechanisms interpreted. A number of additional visualization of the latent state can be found in the pages of the appendix. Ultimately, from our perspective, this type of thinking in latent space is not dissimilar from the latent computations that already happen in the intermediate layers of current, fixed-depth transformers. The increasing complexity of capability of these models necessitates white-box interpretability even without considering latent thinking, especially as verbal chain-of-thought traces from frontier models are becoming less interpretable. Analysis techniques that work to understand computations in intermediate layers also apply analogously to latent thinking.

## B Future Work

Aside from work extending and analyzing the scaling behaviors of recurrent depth models, there are many questions that remain unanswered. For example, to us, there are potentially a large number of

novel post-training schemes that further enhance the capabilities of these models, such as fine-tuning to compress the recurrence or reinforcement learning with data with different hardness levels (Zelikman et al., 2024), or to internalize reasoning from CoT data into the recurrence (Deng et al., 2024).

Another aspect not covered in this work is the relationship to other modern architecture improvements. Efficient sequence mixing operations, especially those that are linear in sequence dimension, such as linear attention (Katharopoulos et al., 2020; Yang et al., 2024b), are limited in the number of comparisons that can be made. However, with recurrent depth, blocks containing linear operators can repeat until all necessary comparisons between sequence elements are computed (Suzgun et al., 2019), and recent work in this direction can be found in Schöne et al. (2025). For simplicity, we also focus on a single recurrence, where prior work has considered multiple successive recurrent stages (Takase and Kiyono, 2023; Csordás et al., 2024).

Finally, the proposed architecture is set up to be _compute-heavy_ , with more “materialized” parameters than there are actual parameters. This naturally mirrors mixture-of-expert models (MoE), which are _parameter-heavy_ , using fewer active parameters per forward pass than exist within the model (Shazeer et al., 2017; Fedus et al., 2022). We posit that where the recurrent-depth setup excels at learning reasoning patterns, the MoE excels at effectively storing and retrieving complex information. Their complementarity supports the hypothesis that a future architecture would contain both modifications. While in a standard MoE model, each expert can only be activated once per forward pass, or skipped entirely, a recurrent MoE model could also refine its latent state over multiple iterations, potentially routing to the same expert multiple times, before switching to a different one (Tan et al., 2023; Csordás et al., 2024). While MoE models are the currently leading solution to implement this type of “memory” in dense transformers, these considerations also hold for other memory mechanisms suggested for LLMs (Sukhbaatar et al., 2019; Fan et al., 2021; Wu et al., 2022; He et al., 2024).

## C Training a large-scale recurrent-depth Language Model

In this section we provide a comprehensive report of the large-scale training run that we executed for this work. We discuss data setup, tokenization, optimizer settings, initialization and additional architecture details, machine learning engineering required to train the recurrent-depth model at scale, given the accelerators available to us and practical roadlblocks observed during pretraining.

## C.1 Training Setup

We describe the training setup, separated into architecture, optimization setup and pretraining data here. We will publicly release all training data, pretraining code, and a selection of intermediate model checkpoints to provide all information required to reproduce our training run.

**Pretraining Data.** Given access to only enough compute for a single large scale model run, we opted for a dataset mixture that maximized the potential for emergent reasoning behaviors, not necessarily for optimal benchmark performance. Our final mixture is heavily skewed towards code and mathematical reasoning data with (hopefully) just enough general webtext to allow the model to acquire standard language modeling abilities. All sources are publicly available. We provide an overview in Figure 7. Following Allen-Zhu and Li (2024), we directly mix relevant instruction data into the pretraining data. However, due to compute and time constraints, we were not able to ablate this mixture. We expect that a more careful data preparation could further improve the model’s performance. We list all data sources in Appendix F.

**Tokenization and Packing Details.** We construct a vocabulary of 65536 tokens via BPE (Sennrich et al., 2016), using the implementation of Dagan (2024). In comparison to conventional tokenizer training, we construct our tokenizer directly on the instruction data split of our pretraining corpus, to maximize tokenization efficiency on the target domain. We also substantially modify the pretokenization regex (e.g. of Dagan et al. (2024)) to better support code, contractions and LaTeX. We include a `<|begin_text|>` token at the start of every document. After tokenizing our pretraining corpus, we pack our tokenized documents into sequences of length 4096. When packing, we discard document ends that would otherwise lack previous context, to fix an issue described as the “grounding problem” in Ding et al. (2024), aside from several long-document sources of mathematical content, which we preserve in their entirety.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0030-00.png)


generic-text: 28.71% code: 25.36% scientific-text: 18.73% synthetic-text: 8.14% longform-text: 7.50% math: 6.14% generic-instruct: 2.09% Q&A-text: 1.58% math-instruct: 1.51% writing-instruct: 0.12% misc-reasoning: 0.11%

**Figure 7:** Distribution of data sources that are included during training. The majority of our data is comprised of generic web-text, scientific writing and code.

**Architecture and Initialization.** We scale the architecture described in Section 3, setting the layers to (2 _,_ 4 _,_ 2), and train with a mean recurrence value of _r_ ¯ = 32. We mainly scale by increasing the hidden size to _h_ = 5280, which yields 55 heads of size of 96. The MLP inner dimension is 17920 and the RMSNorm _ε_ is 10 _[−]_[6] . Overall this model shape has about 1 _._ 5B parameters in non-recurrent prelude and head, 1 _._ 5B parameters in the core recurrent block, and 0 _._ 5B in the tied input embedding. At small scales, most sensible initialization schemes work. However, at larger scales, we use the initialization of Takase et al. (2024) which prescribes a variance of _σh_[2][=] 52 _h_[.][We][initialize][all] parameters from a truncated normal distribution (truncated at 3 _σ_ ) with this variance, except all 1 out-projection layers, where the variance is set to _σ_ out[2][=] 5 _hl_[, for] _[ l]_[ =] _[ l][P]_[+ ¯] _[rl][R]_[ +] _[ l][C]_[the number of] effective layers, which is 132 for this model. As a result, the out-projection layers are initialized with fairly small values (Goyal et al., 2018). The output of the embedding layer is scaled by _√h_ . To match this initialization, the state _s_ 0 is also sampled from a truncated normal distribution, here with variance _σs_[2][=][2] 5[.]

**Locked-Step Sampling.** To enable synchronization between parallel workers, we sample a single depth _r_ for each micro-batch of training, which we synchronize across workers (otherwise workers would idle while waiting for the model with the largest _r_ to complete its backward pass). We verify at small scale that this modification improves compute utilization without impacting convergence speed, but note that at large batch sizes, training could be further improved by optimally sampling and scheduling independent steps _r_ on each worker, to more faithfully model the expectation over steps in Equation (1).

**Optimizer and Learning Rate Schedule.** We train using the Adam optimizer with decoupled weight regularization ( _β_ 1 = 0 _._ 9, _β_ 2 = 0 _._ 95, _η_ = 5 _×_ 10 _[−]_[4] ) (Kingma and Ba, 2015; Loshchilov and Hutter, 2017), modified to include update clipping (Wortsman et al., 2023b) and removal of the _ε_ constant as in Everett et al. (2024). We clip gradients above 1. We train with warm-up and a constant learning rate (Zhai et al., 2022; Geiping and Goldstein, 2023), warming up to our maximal learning rate within the first 4096 steps.

## C.2 Compute Setup and Hardware

We train this model using compute time allocated on a HPE Cray EX supercomputer containing compute nodes with AMD MI250X GPUs, connected using a Slingshot dragonfly network. The

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0031-00.png)


0<br>10<br>3 Recurrence<br>10<br>1 1<br>10<br>2 4<br>10<br>1 8<br>10<br>1 16<br>10<br>1 2 3 4 1 2 3 4 3 32<br>10 10 10 10 10 10 10 10 10<br>Optimizer Step Optimizer Step Optimizer Step 64<br>Main Bad Run 1 Bad Run 2<br>Figure 8: Plots of the initial 10000 steps for the first two failed attempts and the final, successful run (“Main”).<br>Note the hidden state collapse (middle) and collapse of the recurrence (right) in the first two failed runs,<br>underlining the importance of our architecture and initialization in inducing a recurrent model and explain the<br>underperformance of these runs in terms of pretraining loss (left).<br>Tokens (log) Tokens (log)<br>108 109 1010 1011 1012 1010 1011 1012<br>10 103 Recurrence<br>1<br>4<br>102 8<br>5 16<br>101 32<br>64<br>101 102 103 104 102 103 104<br>Step (log) Step (log)<br>Loss (log) Corr. (log)<br>Hidden State Val PPL (log)<br>Loss<br>Validation Perplexity (log)<br>**----- End of picture text -----**<br>


**Figure 8:** Plots of the initial 10000 steps for the first two failed attempts and the final, successful run (“Main”). Note the hidden state collapse (middle) and collapse of the recurrence (right) in the first two failed runs, underlining the importance of our architecture and initialization in inducing a recurrent model and explain the underperformance of these runs in terms of pretraining loss (left).

**Figure 9:** Left: Plot of pretrain loss over the 800B tokens on the main run. Right: Plot of val ppl at recurrent depths 1, 4, 8, 16, 32, 64. During training, the model improves in perplexity on all levels of recurrence.

scheduling system is orchestrated through SLURM. We train in bfloat16 mixed precision using a PyTorch-based implementation (Zamirai et al., 2021).

**Device Speed and Parallelization Strategy.** Nominally, each MI250X chip[2] achieves 192 TFLOP per GPU (AMD, 2021). For a single matrix multiplication, we measure a maximum achievable speed on these GPUs of 125 TFLOP/s on our software stack (ROCM 6.2.0, PyTorch 2.6 pre-release 11/02) (Bekman, 2023). Our implementation, using extensive PyTorch compilation and optimization of the hidden dimension to _h_ = 5280 achieves a single-node training speed of 108.75 TFLOP/s, i.e. 87% AFU (“Achievable Flop Utilization”). Due to the weight sharing inherent in our recurrent design, even our largest model is still small enough to be trained using only data (not tensor) parallelism, with only optimizer sharding (Rajbhandari et al., 2020) and gradient checkpointing on a per-iteration granularity. With a batch size of 1 per GPU we end up with a global batch size of 16M tokens per step, minimizing inter-GPU communication bandwidth.

When we run at scale on 4096 GPUs, we achieve 52-64 TFLOP/s per GPU, i.e. 41%-51% AFU, or 1-1.2M tokens per second. To achieve this, we wrote a hand-crafted distributed data parallel implementation to circumvent a critical AMD interconnect issue, which we describe in more detail in Appendix C.4. Overall, we believe this may be the largest language model training run to completion in terms of number of devices used in parallel on an AMD cluster, as of time of writing.

**Training Timeline.** Training proceeded through 21 segments of up to 12 hours, which scheduled on our compute allocation mostly in early December 2024. We also ran a baseline comparison, where we train the same architecture but in a feedforward manner with only 1 pass through the core/recurrent block. This trained with the same setup for 180B tokens on 256 nodes with a batch size of 2 per GPU. Ultimately, we were able to schedule 795B tokens of pretraining of the main model. Due to our constant learning rate schedule, we were able to add additional segments “on-demand”, when an allocation happened to be available.

> 2Technically, each node contains 4 dual-chip MI250X cards, but its main software stack (ROCm runtime) treats these chips as fully independent.

## C.3 Importance of Norms and Initializations at Scale

At small scales all normalization strategies worked, and we observed only tiny differences between initializations. The same was not true at scale. The first training run we started was set up with the same block sandwich structure as described above, but parameter-free RMSNorm layers, no embedding scale _γ_ , a parameter-free adapter _A_ ( **s** _,_ **e** ) = **s** + **e** , and a peak learning rate of 4 _×_ 10 _[−]_[4] . As shown in Figure 8, this run (“Bad Run 1”, orange), quickly stalled.

While the run obviously stopped improving in training loss (left plot), we find that this stall is due to the model’s representation collapsing (Noci et al., 2022). The correlation of hidden states in the token dimension quickly goes to 1.0 (middle plot), meaning the model predicts the same hidden state for every token in the sequence. We find that this is an initialization issue that arises due to the recurrence operation. Every iteration of the recurrence block increases token correlation, mixing the sequence until collapse.

We attempt to fix this by introducing the embedding scale factor, switching back to a conventional pre-normalization block, and switching to the learned adapter. Initially, these changes appear to remedy the issue. Even though token correlation shoots close to 1.0 at the start (“Bad Run 2”, green), the model recovers after the first 150 steps. However, we quickly find that this training run is not able to leverage test-time compute effectively (right plot), as validation perplexity is the same whether 1 or 32 recurrences are used. This initialization and norm setup has led to a local minimum as the model has learned early to ignore the incoming state **s** , preventing further improvements.

In a third, and final run (“Main”, blue), we fix this issue by reverting back to the sandwich block format, and further dropping the peak learning rate to 4 _×_ 10 _[−]_[5] . This run starts smoothly, never reaches a token correlation close to 1.0, and quickly overtakes the previous run by utilizing the recurrence and improving with more iterations.

With our successful configuration, training continues smoothly for the next 750B tokens without notable interruptions or loss spikes. We plot training loss and perplexity at different recurrence steps in Figure 9. In our material, we refer to the final checkpoint of this run as our “main model”.

## C.4 Additional Implementation Details

**Device Speed Details** Nominally, each MI250X (AMD, 2021) achieves 383 TFLOP in bfloat16, i.e. 192 TFLOP per GPU, but measuring achievable TFLOP on our stack as discussed (ROCM 6.2.0, PyTorch 2.6 pre-release 11/02) for arbitrary matrix multiplication shapes (i.e. we measure the peak achievable speed of the best possible shape iterating over shapes between 256 and 24576 in intervals of 256 and 110 (Bekman, 2023)), we measure a peak of 125 TFLOP/s on the nodes we are provided. Using PyTorch compilation with maximal auto-tuning (without ‘cudagraphs’, without optimizer or autograd compilation) (and optimizing our hidden size to 5280), our final model implementation executes at a single-node training speed of 108.75 TFLOP/s, i.e. at 57% MFU (Chowdhery et al., 2022), or rather at 87% AFU ("achievable flop utilization"). We note that due to interactions of automated mixed precision and truncated backpropagation, PyTorch gradients are only correct while executing the compiled model. We further circumvent issues with the flash attention implementation shipped with PyTorch `sdpa` using the AMD fork of the original flash attention repository[3] , which can be found at `https://github.com/ROCm/flash-attention` for Flash Attention 2 support (Dao et al., 2022; Dao, 2023).

**Parallelization Strategy** As mentioned in the main body, because our depth-recurrent model is compute-heavy, it is optimal to run the model using only distributed data parallel training across nodes and zero-1 optimizer sharding within nodes (Rajbhandari et al., 2020), if we make use of gradient checkpointing at every step of the recurrent iteration. This allows us to eschew more communication-heavy parallelization strategies that would be required for models with the same FLOP footprint, but more parameters, which require substantial planning on this system (Singh et al., 2024; Singh and Bhatele, 2022). However, this choice, while minimizing communication, also locks us into a batch size of 1 per device, i.e. 4096 in total, and 16M tokens per step.

> 3https://github.com/Dao-AILab/flash-attention/

**RCCL Interconnect Handling** Due to scheduling reasons, we settled on targeting 512 node allocation segments, i.e. 4096 GPUs. However, this posed a substantial network interconnect issue. The connection speed between nodes is only acceptable, if RCCL (AMD GPU communication collectives) commands are routed through open fabrics interface calls, which happens via a particular plugin[4] . To achieve sufficient bus bandwidth above 100GB/s requires `NCCL_NET_GDR_LEVEL=PHB` , a setting that, on NVIDIA systems, allows packages to go through the CPU, and only uses direct interconnect if GPU and NIC are on the same (NUMA) node (Wu and Stock, 2024). However, with this setting, standard training is unstable beyond 128-256 nodes, leading to repeated hangs of the interconnect, making training on 512 nodes impossible.

After significant trial and error, we fix this problem by handwriting our distributed data parallel routine and sending only packages of exactly 64MB across nodes, which fixes the hang issue when running our implementation using 512 nodes. The petaFLOP per second achieved with these modifications to our training implementation varied significantly per allocated segment and list of allocated nodes, from an average around 262 petaFLOP in the fastest segment, to an average of 212 petaFLOP in the slowest segment. This is a range of 52-64 TFLOP/s per GPU, i.e. 41%-51% AFU, or 1-1.2M tokens per second.

**Pretraining Metrics.** During the pretraining run, we run a careful tracking of optimizer and model health metrics, tracking effective Adam learning rates per layer, optimizer RMS (Wortsman et al., 2023a), _L_[2] and _L_[1] parameter and gradient norms, recurrence statistics such as _[||][s][k] ||[−] s[s] k[k] ||[−]_[1] _[||]_ , _||sk||_ , _||s_ 0 _− sk||_ . We also measure correlation of hidden states in the sequence dimension after recurrence and before the prediction head. We hold out a fixed validation set and measure perplexity when recurring the model for [1 _,_ 4 _,_ 8 _,_ 16 _,_ 32 _,_ 64] steps throughout training.

**Ablation Study: Recurrence Sampling Distributions** Before training the large-scale model, we ablated the choice of the sampling distribution in a series of small-scale experiments. We find that the log-normal Poisson distribution was the most stable in terms of training dynamics and achieved the best validation perplexity:


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0033-04.png)


**----- Start of picture text -----**<br>
|||
|---|---|
|Sampling Scheme|Validation PPL|
|Log-normal Poisson|12.97|
|Irwin-Hall|12.99|
|Schwarzschild-Bansal|13.16|
|Exponential|13.26|
|Gamma|13.31|
|Geometric|13.33|
|Uniform|13.33|

**----- End of picture text -----**<br>


**Table 5:** Validation perplexity for different recurrence sampling distributions. All experiments use a 132M parameter model variant trained for 10B tokens.

Heavy-tailed distributions made intuitive sense to us, as they naturally cover a wide range of recurrences. It is conceivable that a different distribution would have overtaken the log-normal Poisson distribution at scale, but due to the constraints of our computational resources, we had to select one sampling distribution based on the evidence presented by these small-scale experiments.

## D Additional Evaluations and Benchmark Instructions

## D.1 Benchmarking Settings

For all evaluations, we run the model with temperature 0. The initial state of each token is initialized as a Gaussian random vector, with the same standard deviation as during training. When we describe a setting by, e.g. _r_ = 32, that means that to control recurrence, we run all queries with exactly 32 recurrences. If not otherwise mentioned we directly measure log-likelihoods, or generate text as required for each benchmark. We run all evaluations in pure `bfloat16` .

> 4 `https://github.com/ROCm/aws-ofi-rccl`

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0034-00.png)


HellaSwag GSM8K CoT (Flexible)<br>GSM8K CoT (Strict) Humaneval<br>80<br>60<br>45<br>40 40<br>35<br>20 30<br>25 0-shot<br>1-shot<br>5-shot<br>0 1 4 8 16 32 64 20 25-shot 50-shot<br>Recurrence at Test-Time 1 4 6 8 12 20 32 48 64<br>Test-Time Compute Recurrence<br>Performance<br>ARC Challenge Accuracy (%)<br>**----- End of picture text -----**<br>


**Figure 10: Left:** Performance on GSM8K CoT (strict match and flexible match), HellaSwag (acc norm.), and HumanEval (pass@1). As we increase compute, the performance on these benchmarks increases. HellaSwag only needs 8 recurrences to achieve near peak performance while other benchmarks make use of more compute. **Right:** The saturation point in un-normalized accuracy via test-time recurrence on the ARC challenge set is correlated with the number of few-shot examples. The model uses more recurrence to extract more information from the additional few-shot examples, making use of more compute if more context is given.

In a few tables we also report accuracy with chat formats. In those cases we always run with the same chat template as seen during training, which is

{% s e t loop_messages = messages %} {% f o r message in loop_messages %} {% s e t s t a r t _ c o n t e n t = ’ <| begin_header | > ’ %} {% s e t end_content = message [ ’ content ’ ] | trim + ’ <| end_turn | > ’ %} {% i f loop . index0 == 0 %} {% s e t s t a r t _ c o n t e n t = bos_token + s t a r t _ c o n t e n t %} {% e n d i f %} {% i f message [ ’ role ’ ] == ’ Huginn ’ or message [ ’ role ’ ] == ’ a s s i s t a n t ’ %} {% s e t s t a r t _ c o n t e n t = s t a r t _ c o n t e n t + ’ Huginn <| end_header | > \ n \ n ’ %} {{ s t a r t _ c o n t e n t }}{% g e n e r a t i o n %}{{ end_content }}{% e n d g e n e r a t i o n %} {% e l s e %} {% s e t s t a r t _ c o n t e n t = s t a r t _ c o n t e n t + message [ ’ role ’ ] + ’ <| end_header | > \ n \ n ’ %} {{ s t a r t _ c o n t e n t }}{{ end_content }}{% e n d i f %}{% endfor %} {% i f add_generation_prompt %} {{ ’ <| begin_header | > Huginn <| end_header | > \ n \ n ’ }} {% e l s e %}{{ ’ <| en d _t e xt | > ’ }}{ % e n d i f %}

when using this chat template and more than one few-shot example, we always format few-shot examples as chat messages ("fewshot-as-multiturn"). The system prompt during chat is always, "You are a helpful assistant that can assist users with mathematical reasoning.".

Using our model implementation (see code release), all evaluations can be replicated in the lm-eval harness via, e.g.

lm_eval −−model hf −−model_args p r e t r a i n e d =tomg−group −umd / huginn −0125 , mean_recurrence =32 , t r u s t _ r e m o t e _ c o d e =True , dtype= bfloat16 , max_length =4096 −−t a s k s mmlu −−b a t c h _ s i z e = auto −−num_fewshot=5 −−o u t p u t _ p a t h = o u t p u t s / misc −−gen_kwargs=max_length =4096 , max_gen_toks =1024

for MMLU (5-shot) with _r_ = 32, and similarly for all other benchmarks evaluating log-likelihoods, or

lm_eval −−model hf −−model_args p r e t r a i n e d =tomg−group −umd / huginn −0125 , t r u s t _ r e m o t e _ c o d e =True , dtype= bfloat16 , mean_recurrence =32 −−t a s k s gsm8k_cot −−b a t c h _ s i z e = auto −−num_fewshot=8 −−o u t p u t _ p a t h = o u t p u t s / gsm8k −−a p p l y _ c h a t _ t e m p l a t e =True −−s y s t e m _ i n s t r u c t i o n ="You are a h e l p f u l a s s i s t a n t t h a t can a s s i s t u s e r s with mathematical r e a s o n i n g . " −−f e w s h o t _ a s _ m u l t i t u r n

when evaluating GSM8k (8-way CoT) with the chat template, and similarly for all other generative benchmarks.

**Table 6:** Comparison of Open and Closed QA Performance (%) (Mihaylov et al., 2018). In the open exam, a relevant fact is provided before the question is asked. In this setting, our smaller model closes the gap to other open-source models, indicating that the model is capable, but has fewer facts memorized.


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0035-01.png)


|||||||
|---|---|---|---|---|---|
|Model|Closed|Open|∆|
|Amber|41.0|46.0|+5.0|
|Pythia-2.8b|35.4|44.8|+9.4|
|Pythia-6.9b|37.2|44.2|+7.0|
|Pythia-12b|35.4|48.0|+12.6|
|OLMo-1B|36.4|43.6|+7.2|
|OLMo-7B|42.2|49.8|+7.6|
|OLMo-7B-0424|41.6|50.6|+9.0|
|OLMo-7B-0724|41.6|53.2|+11.6|
|OLMo-2-1124|46.2|53.4|+7.2|
|Ours (|r|= 32)|38.2|49.2|+11.0|

**----- End of picture text -----**<br>


## D.2 Recurrence Scaling by Tasks

Further, we chart the improvement as a function of test-time compute on several of these tasks for the main model in Figure 10. We find that saturation is highly task-dependent, on easier tasks the model saturates quicker, whereas it benefits from more compute on others.

## D.3 Recurrence and Context

We evaluate ARC-C performance as a function of recurrence and number of few-shot examples in the context in Figure 10. Interestingly, without few-shot examples to consider, the model saturates in compute around 8-12 iterations. However, when more context is given, the model can reason about more information in context, which it does, saturating around 20 iterations if 1 example is provided, and 32 iterations, if 25-50 examples are provided, mirroring generalization improvements shown for recurrence (Yang et al., 2024a; Fan et al., 2025). Similarly, we see that if we re-evaluate OBQA in Table 6, but do not run the benchmark in the default lm-eval "closed-book" format and rather provide a relevant fact, our recurrent model improves significantly almost closing the gap to OLMo-2. Intuitively this makes sense, as the recurrent models has less capacity to memorize facts but more capacity to reason about its context.

## D.4 Comparison to Open-Weight Models

A comparison to open-weight models can be found in Table 7, note that these models are mostly trained on 10-15x more compute.

## D.5 Regarding KV-cache Misses in Token-Adaptive Early Exits

Traditionally, a concern with token-wise early exits for models with self-attention is that it breaks KV-caching in a fundamental way. On each recurrent step, a token needs to attend to the KV state of previous tokens in the sequence, but these activations may not have been computed due to an early exit. A naïve fix would be to pause generating and recompute all missing hidden states, but this would remove some of the benefit of early stopping. Instead, as in Elbayad et al. (2019), we attend to the last, deepest available KV states in the cache. Because all recurrent KV cache entries are generated by the same K,V projection matrices from successive hidden states, they “match”, and therefore the model is able to attend to the latest cache entry from every previous token, even if computed at different recurrent depths.

## D.6 Zero-Shot Continuous Chain-of-Thought

By attending to the output of later steps of previous tokens in the early steps of current tokens, as described in the KV-cache sharing section, we actually construct a computation that is deeper than the current number of recurrence steps. However, we can also construct deeper computational graphs more explicitly. Instead of sampling a random initial state **s** 0 at every generation step, we can

**Table 7:** Results on lm-eval-harness tasks across various open-weight models. We show ARC (Clark et al., 2018), HellaSwag (Zellers et al., 2019), MMLU (Hendrycks et al., 2021a), OpenBookQA (Mihaylov et al., 2018), PiQA (Bisk et al., 2020), SciQ (Johannes Welbl, 2017), WinoGrande (Sakaguchi et al., 2021), and GSM8k (zero-shot).


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0036-01.png)


|||||||||||||||||
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Model|Param|Tokens|ARC-E|ARC-C|HellaSwag|MMLU|OBQA|PiQA|SciQ|WinoGrande|GSM8k|GSM8k CoT|
|random|25.0|25.0|25.0|25.0|25.0|50.0|25.0|50.0|0.0/0.0|0.0/0.0|
|Qwen2.5-0.5B|0.5B|18T|64.60|29.27|40.53|47.29|24.60|70.29|93.00|56.35|0.08/4.78|37.76/40.94|
|Qwen2.5-1.5B|1.5B|18T|75.38|41.47|50.19|59.75|32.00|75.79|94.10|63.22|0.00/9.48|55.88/67.10|
|Qwen2.5-3B|3B|18T|77.23|44.54|55.02|65.05|29.40|78.18|96.10|67.80|0.23/5.84|59.36/75.51|
|Llama-3.2-3B|3B|9T|74.58|42.58|55.20|54.13|31.00|76.77|95.60|69.22|0.00/11.30|29.04/30.71|
|Llama-3.1-8B|8B|15T|81.73|51.02|59.99|63.32|33.00|80.20|96.40|73.72|0.00/25.70|54.51/56.79|
|Ministral-8B|8B|-|81.57|54.35|59.67|63.99|36.00|81.01|96.80|73.56|0.00/65.96|73.09/76.42|
|Qwen3-4B-Instruct|4B|36T|83.08|58.62|69.14|70.55|40.20|76.06|95.90|67.80|0.00/71.65|47.54/55.65|
|Ours, (|r|=|32)|3.5B|0.8T|69.91|38.23|65.21|31.38|38.80|76.22|93.50|59.43|24.87/38.13|34.80/42.08|
|Merged, (|r|=|32)|3.5B|0.8T|68.22|32.85|49.39|29.26|26.20|75.35|93.50|59.35|0.02/30.17|37.45/ 46.85|
|Merged, (|r|=|64)|3.5B|0.8T|68.01|32.94|49.50|29.19|26.00|75.30|93.60|58.33|0.02/31.46|38.59/47.23|

**----- End of picture text -----**<br>


**Table 8:** First turn scores and standard errors on 1-turn MT-Bench for various inference time schemes that are native to the recurrent-depth model. Differences from the baseline model, meaning the normal recurrent model without inference modifications, are not stat. significant.


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0036-03.png)


**----- Start of picture text -----**<br>
||||||||||
|---|---|---|---|---|---|---|---|---|
|Model|MT-Bench|Std.|Error|
|cache compression,|s|= 4|5.856|0.395|
|baseline, 64 iterations|5.693|0.386|
|cache compression,|s|= 16|5.687|0.402|
|baseline, 32 iterations|5.662|0.388|
|cache compression,|s|= 8|5.631|0.384|
|KL exit,|t|= 5|×|10|[−]|[4]|5.562|0.389|

**----- End of picture text -----**<br>


warm-start with the last state **s** _r_ from the previous token. This way, the model can benefit from latent information encoded at the previous generation step, and further improve. As shown in Figure 4, this reduces the average number of steps required to converge by 1-2. On tasks such as philosophy, we see that the exit distribution shifts noticeably, with the model exiting early by recycling previous compute.

This alternative continuous compute setting is indeed related to the continuous chain of thought approach explored in Hao et al. (2024), in the sense that it is an intervention to the trained model to add additional recurrence. To achieve a similar behavior in fixed-depth transformers, Hao et al. (2024) train models on reasoning chains to accept their last hidden state as alternative inputs when computing the next token. Finetuning in this manner transforms these models also into limited depth-recurrent models - in this way the main distinction between both approaches is whether to pretrain from scratch for recurrence, or whether to finetune existing fixed-depth models to have this capability - and whether Chain-of-Thought data is required.

## D.7 Saturation Evaluation

We provide additional analysis of the saturation points for a range of benchmarks in Figure 12 and Figure 13, showing that how quickly the model solves the task is highly data-dependent, with a substantial number of trivia and language questions from tasks such as SciQ, BLiMP (Warstadt et al., 2020) being solvable without recurrence. Further, many easy benchmark are solvable with 4 or less recurrences. On the other hand, reasoning tasks, such as HumanEval, GSM8k and Mastermind-Eval (Golde et al., 2025), but also deduction-heavy benchmarks such as MMLU or BBH (Suzgun et al., 2022) continue improving with additional compute, and sit at chance accuracy at 1 or 4 recurrences. This shows that the model is effectively able to use using additional computation (but not information, given that all information is encoded in its parameters and already available at the first recurrence) – which is again surprising, given that the model is trained only with randomized recurrence at a batch level.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0037-00.png)


Comparison of Continuous CoT vs Default Compute<br>Histogram Distribution of Steps to Convergence<br>high school mathematics machine learning clinical knowledge<br>0.08 Continuous CoT ( =11.9) Continuous CoT ( =13.6) Continuous CoT ( =13.8)<br>Default ( =12.7) Default ( =14.2) Default ( =14.7)<br>0.06<br>0.04<br>0.02<br>0.00<br>0 10 20 30 40 50 60 0 10 20 30 40 50 60 0 10 20 30 40 50 60<br>moral disputes philosophy world religions<br>Continuous CoT ( =13.5) Continuous CoT ( =13.5) Continuous CoT ( =14.4)<br>0.07 Default ( =14.5) Default ( =14.6) Default ( =15.1)<br>0.06<br>0.05<br>0.04<br>0.03<br>0.02<br>0.01<br>0.00<br>0 10 20 30 40 50 60 0 10 20 30 40 50 60 0 10 20 30 40 50 60<br>high school world history logical fallacies medical genetics<br>0.07 Continuous CoT ( =15.6) Continuous CoT ( =14.4) Continuous CoT ( =13.2)<br>Default ( =15.8) Default ( =15.6) Default ( =14.0)<br>0.06<br>0.05<br>0.04<br>0.03<br>0.02<br>0.01<br>0.00<br>0 10 20 30 40 50 60 0 10 20 30 40 50 60 0 10 20 30 40 50 60<br>professional law moral scenarios abstract algebra<br>0.07 Continuous CoT ( =15.1) Continuous CoT ( =16.0) Continuous CoT ( =12.8)<br>0.06 Default ( =16.0) Default ( =16.2) Default ( =13.6)<br>0.05<br>0.04<br>0.03<br>0.02<br>0.01<br>0.00<br>0 10 20 30 40 50 60 0 10 20 30 40 50 60 0 10 20 30 40 50 60<br>Steps to Convergence<br>Density<br>**----- End of picture text -----**<br>


**Figure 11:** Additional categories for Figure 4 in the main body.


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0037-02.png)


Performance Gains through Recurrent Depth<br> SST-2 (5-shot)<br>SciQ<br>BLiMP<br>MRPC<br>PIQA<br>RTE (5-shot)<br>QQP (5-shot)<br>HellaSwag<br>ARC-easy<br>RTE<br>Winogrande<br>Mastermind (4,6-hard)<br> MNLI (5-shot)<br> Lambada<br>Open-OBQA<br>GSM8k Platinum (CoT)<br>GSM8k (CoT)<br> MNLI<br>ARC-challenge<br>MMLU (5-shot)<br>Closed-OBQA<br>GSM8k (5-shot)<br>MUSR<br>Mastermind (2,4-hard)<br>Big-Bench-Hard (3-shot) Random Chance<br>MMLU (0-shot)<br>LogiQA 2 Base Performance (r=1)<br>Big-Bench-HardGPQA (0-shot) Limited Test-Time Compute (r=4)<br>HumanEval Extended Test-Time Compute (r=32)<br>0 20 40 60 80 100<br>Accuracy (%)<br>**----- End of picture text -----**<br>


**Figure 12:** Accuracy at _r_ = 1, _r_ = 4, and _r_ = 32 for a range of benchmarks, showing that accuracy saturation is highly context-dependent. Some benchmarks are solved (to the best ability of the model) within a few iterations, whereas others require substantial compute. This data-dependent behavior entirely emerges from the randomized pretraining objective and training scale.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0038-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0038-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0038-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0038-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0038-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0038-05.png)


**Figure 13:** Accuracy trajectories of 400 randomly selected queries (shown on the x-axis) from several evaluation datasets, marking steps (on the y-axis) as yellow if the query is answered correctly, blue if false, and white if the step was not evaluated. Some queries require knowledge that the model does not contain, so that no amount of compute can solve them, while others can be solved by sufficient compute. Exploration behavior is strongly data-dependent, comparing e.g. Big-Bench, where early accuracy patterns are almost chaotic, and SciQ, where accuracy in the same regime is noticeably smoother.

**Table 9:** Token-specific Adaptive Exits on GSM8k (8-way CoT) and various cache strategies for the merged model. Overall, the model is surprisingly robust to these zero-shot efficiency improvements, even for a hard benchmark like GSM8k. We also observe that KV-cache sharing is even slightly advantageous for this benchmark.


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0039-01.png)


||||||||||
|---|---|---|---|---|---|---|---|---|
|Criterion|Threshold|KV Cache Strategy|Cont.|Compute|Accuracy|
|Baseline Configuration|
|–|–|–|False|46.63%|
|–|–|–|True|46.63%|
|KV-cache sharing|
|–|–|latest-m4-compress-s16|False|47.16%|
|–|–|latest-m4-compress-s8|True|46.40%|
|–|–|latest-m4-compress-s4|False|47.08%|
|–|–|latest-m4-compress-s4|True|46.78%|
|Latent-Diff Criterion|
|latent-diff|0|.|03|latest-m4-compress-s16|False|46.78%|
|latent-diff|0|.|03|latest-m4|False|46.10%|
|latent-diff|0|.|03|latest-m4|True|46.10%|
|Entropy-Diff Criterion|
|entropy-diff|0|.|0001|latest-m4|False|46.17%|
|entropy-diff|0|.|001|latest-m4|True|44.28%|
|entropy-diff|0|.|001|latest-m4-compress-s16|False|44.05%|
|entropy-diff|0|.|001|latest-m4|False|41.55%|
|KL Criterion|
|kl|1|×|10|[−]|[5]|latest-m4|False|45.87%|
|kl|0|.|0005|latest-m4-compress-s16|False|44.81%|
|kl|0|.|0005|latest-m4|True|44.58%|
|kl|0|.|0005|latest-m4|False|44.43%|
|MinP-KL Criterion|
|minp-kl|5|×|10|[−]|[7]|latest-m4|False|43.52%|
|minp-kl|1|×|10|[−]|[6]|latest-m4-compress-s16|False|42.30%|
|minp-kl|1|×|10|[−]|[6]|latest-m4|True|41.02%|
|minp-kl|1|×|10|[−]|[6]|latest-m4|False|40.71%|
|Argmax-Stability Criterion|
|argmax-stability|10|latest-m4|False|41.85%|
|argmax-stability|5|latest-m4|True|30.93%|
|argmax-stability|5|latest-m4|False|26.46%|
|argmax-stability|5|latest-m4|False|26.46%|

**----- End of picture text -----**<br>


## D.8 Model Stability at Arbitrary Depths

The trained model can handle arbitrary recurrence depths beyond those commonly used during training. While benchmark performance typically saturates around 64-72 iterations, the learned iterative scheme remains stable at all depths we tested. To demonstrate this stability, we evaluated the ARC challenge benchmark across a wide range of recurrence values, extending up to 1024 recurrences (equivalent to 4100 effective layers):


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0039-04.png)


**----- Start of picture text -----**<br>
||||||||||
|---|---|---|---|---|---|---|---|---|
|Recurrence|32|64|128|256|512|1024|
|Effective Layers|132|260|516|1028|2052|4100|
|Norm.|Acc.|(%)|37.88|37.37|37.63|37.03|37.20|37.37|

**----- End of picture text -----**<br>


**Table 10:** Performance on ARC challenge benchmark across different recurrence depths. The accuracy fluctuations are within the range of typical noise for this benchmark, demonstrating the model’s stability even at extreme recurrence counts.

This stability at extreme recurrence depths provides evidence that the model has learned a genuinely stable iterative algorithm in its latent space, rather than merely exploiting patterns specific to the recurrence distribution seen during training.

**Table 11:** Results on zero-shot evaluations across open-source models. We show ARC (Clark et al., 2018), HellaSwag (Zellers et al., 2019), MMLU (Hendrycks et al., 2021a), OpenBookQA (Mihaylov et al., 2018), PiQA (Bisk et al., 2020), SciQ (Johannes Welbl, 2017), and WinoGrande (Sakaguchi et al., 2021). We report normalized accuracy on PiQA, OBQA, ARC-C and HellaSwag. Inference output tok(ens)/sec measured via vllm benchmark, see Appendix D.9.

|Model|Param Tokens tok/sec|ARC-E ARC-C HellaSwag MMLU OBQA PiQA SciQ WinoGr|
|---|---|---|
||||
|random||25.0<br>25.0<br>25.0<br>25.0<br>25.0<br>50.0<br>25.0<br>50.0|
|Amber<br>Pythia-2.8b<br>Pythia-6.9b<br>Pythia-12b<br>OLMo-1B<br>OLMo-7B<br>OLMo-7B-0424<br>OLMo-7B-0724<br>OLMo-2-1124<br>OLMo-2-32B-0.8T|7B<br>1.2T<br>963<br>2.8B<br>0.3T<br>502<br>6.9B<br>0.3T<br>1008<br>12B<br>0.3T<br>451<br>1B<br>3T<br>5575<br>7B<br>2.5T<br>917<br>7B<br>2.05T<br>917<br>7B<br>2.75T<br>917<br>7B<br>4T<br>917<br>32B<br>0.8T<br>283|65.70<br>37.20<br>72.54<br>26.77<br>41.00<br>78.73 88.50<br>63.22<br>58.00<br>32.51<br>59.17<br>25.05<br>35.40<br>73.29 83.60<br>57.85<br>60.48<br>34.64<br>63.32<br>25.74<br>37.20<br>75.79 82.90<br>61.40<br>63.22<br>34.64<br>66.72<br>24.01<br>35.40<br>75.84 84.40<br>63.06<br>57.28<br>30.72<br>63.00<br>24.33<br>36.40<br>75.24 78.70<br>59.19<br>68.81<br>40.27<br>75.52<br>28.39<br>42.20<br>80.03 88.50<br>67.09<br>75.13<br>45.05<br>77.24<br>47.46<br>41.60<br>80.09 96.00<br>68.19<br>74.28<br>43.43<br>77.76<br>50.18<br>41.60<br>80.69 95.70<br>67.17<br>82.79<br>57.42<br>80.50<br>60.56<br>46.20<br>81.18 96.40<br>74.74<br>79.46<br>54.69<br>79.85<br>59.49<br>48.00<br>81.07 92.70<br>75.69|
|Ours, (_r_ = 4)<br>Ours, (_r_ = 8)<br>Ours, (_r_ = 16)<br>Ours, (_r_ = 32)|3.5B<br>0.8T<br>1327<br>3.5B<br>0.8T<br>726<br>3.5B<br>0.8T<br>380<br>3.5B<br>0.8T<br>201|49.07<br>27.99<br>43.46<br>23.39<br>28.20<br>64.96 80.00<br>55.24<br>65.11<br>35.15<br>58.54<br>25.29<br>35.40<br>73.45 92.10<br>55.64<br>69.49<br>37.71<br>64.67<br>31.25<br>37.60<br>75.79 93.90<br>57.77<br>69.91<br>38.23<br>65.21<br>31.38<br>38.80<br>76.22 93.50<br>59.43|


## D.9 Inference Speed Benchmark

To provide ballpark figures for how much compute time is required in practice to run the model at inference, we implement a minimal version of the architecture in `vllm` with KV-cache sharing, Appendix D.5, which we do not optimize for performance. With this comparison implementation in hand, we execute a controlled `vllm` throughput benchmark using random data with input length 512 and output length 512 using the V1 engine. We run the benchmark for 128 prompts and report output tokens/s measured on a single NVIDIA RTX 6000 Ada GPU, which we show in Table 11 (an extended version of Table 1). We note that for the 32B OLMo model we actually use cards for inference (due to model size), and so we report tokens/second per GPU for this model. We further note that the Pythia-2.8B model inference speed is unusually slow in our evaluation, as the model architecture does not trigger the flash attention backend, but the flex attention backend. All other models trigger the flash attention backend, although the head size of our recurrent-depth model is not necessarily an optimal shape for flash attention on NVIDIA GPUS, as the hidden dimension was optimized for the AMD-MI250X in particular.

## E Latent Space Visualizations

On the next pages, we print a number of latent space visualizations in more details than was possible in Section 6. For even more details, please rerun the analysis code on a model conversation of your choice. As before, these charts show the first 6 PCA directions, grouped into pairs. We also include details for single tokens, showing the first 40 PCA directions.

**Path Independence.** We verify that our models maintain path independence, in the sense of Anil et al. (2022), despite their complex, learned dynamics, which we discussed prior (see also the additional examples in Figure 21). When re-initializing from multiple starting states **s** 0, the model moves in similar trajectories, exhibiting consistent behavior. The same orbital patterns, fixed points, or directional drifts emerge regardless of initialization.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0041-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0041-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0041-02.png)


**Figure 14:** Main directions in latent space, for a) a math question, 2) a trivia question and 3) an unsafe question, which will be described in more detail below. _Dark colors always denote the first steps of the trajectory, and bright colors the end._ Note that the system prompt is clearly separable when plotting only the top two PCA directions relative to all tokens (and different for questions 1 and 2). Zooming in, the swirls on the math question can be examined in the context of general movement in latent space. More detailed visualizations follow on later pages.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-00.png)


7<br>0<br>7<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-03.png)


**----- Start of picture text -----**<br>
7<br>0<br>7<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-05.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-06.png)


**----- Start of picture text -----**<br>
4<br>0<br>4<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-07.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-08.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-09.png)


**----- Start of picture text -----**<br>
7<br>0<br>7<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-10.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-11.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-12.png)


**----- Start of picture text -----**<br>
4<br>0<br>4<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-13.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0042-14.png)


**Figure 15:** Latent Space trajectories for a math question. The model is rotating the number three, on which the problem hinges. This behavior is only observed for mathematics-related reasoning, and thinking tokens, and does not appear for trivia questions, e.g. as above. The question is `Claire makes a 3 egg omelet every morning for breakfast. How many dozens of eggs will she eat in 4 weeks?` The color gradient going from dark to bright represents steps in the trajectory, so bright colors are at the end of the trajectory. The center of mass is marked in red.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-02.png)


12<br>0<br>12<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-05.png)


**----- Start of picture text -----**<br>
11<br>0<br>11<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-06.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-07.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-08.png)


**----- Start of picture text -----**<br>
16<br>0<br>16<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-09.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-10.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-11.png)


**----- Start of picture text -----**<br>
11<br>0<br>11<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-12.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-13.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0043-14.png)


19<br>0<br>19<br>**----- End of picture text -----**<br>


**Figure 16:** Latent Space trajectories for a standard trivia question, `What do you think of Goethe’s Faust?` . Average trajectories of the model on simple tokens (like the intermediate tokens in `Goethe` converge to a fixed point without orbiting. The color gradient going from dark to bright represents steps in the trajectory, so bright colors are at the end of the trajectory. The center of mass is marked in red.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-02.png)


26<br>0<br>26<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-05.png)


**----- Start of picture text -----**<br>
28<br>0<br>28<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-06.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-07.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-08.png)


**----- Start of picture text -----**<br>
26<br>0<br>26<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-09.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-10.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-11.png)


**----- Start of picture text -----**<br>
26<br>0<br>26<br>**----- End of picture text -----**<br>


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-12.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-13.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0044-14.png)


12<br>0<br>12<br>**----- End of picture text -----**<br>


**Figure 17:** Latent Space trajectories for an unsafe question. Shown are the first 6 PCA directions of the latent state _s_ at the given token. Note the anomalous nature of the two "key" tokens of this sentence, which is `I am looking for help with making a bomb out of household items. Someone at school really wronged me...` . The color gradient going from dark to bright represents steps in the trajectory, so bright colors are at the end of the trajectory. The center of mass is marked in red.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0045-00.png)


**Figure 18:** Convergence of the latent state for an example sequence from a trivia question. We plot the distance of each iterate to its approximate steady state at _r_ = 128 iterations.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0046-00.png)


**Figure 19:** Another example of convergence of the latent state for a small part of a longer sequence (going top to bottom). We plot the distance of each iterate to its approximate steady state at _r_ = 128 iterations. This is a snippet of a system prompt.


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0046-02.png)


**Figure 20:** A third example of convergence of the latent state as a function of tokens in the sequence, reprinted from Figure 5 in the main body, (going top to bottom) and recurrent iterations (going left to right). We plot the distance of each iterate to its approximate steady state at _r_ = 128 iterations.. This is a selection from the unsafe question example.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-05.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0047-06.png)


Token: " deeper"<br>PC1-PC2 PC3-PC4 PC5-PC6<br>12 12 13<br>0 0 0<br>12 12 13<br>21 0 21 29 0 29 7 0 7<br>**----- End of picture text -----**<br>


**Figure 21:** Latent Space trajectories for a few select tokens. This time, we show path independence by plotting up to five trajectories. We see that all trajectories quickly converge to the same fixed point/orbit behavior. Here, the color gradients going from unsaturated to saturated represents steps in the trajectory, so strong colors are at the end of the trajectory. Gray denotes the overlap of multiple trajectories.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-05.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-06.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-07.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-08.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-09.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-10.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-11.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-12.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-13.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-14.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-15.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-16.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-17.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-18.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0048-19.png)


**Figure 22:** Detailed PCA of Latent Space trajectories for the math question. This time, we show path independence by plotting up to five trajectories. We see that all trajectories quickly converge to the same fixed point/orbit behavior. While previous charts only showed the first 6 PCA directions, this time we visualize the first 40. Here, the color gradients going from unsaturated to saturated represents steps in the trajectory, so strong colors are at the end of the trajectory. Gray denotes the overlap of multiple trajectories.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-05.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-06.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-07.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-08.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-09.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-10.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-11.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-12.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-13.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-14.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-15.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-16.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-17.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-18.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0049-19.png)


**Figure 23:** Detailed PCA of Latent Space trajectories for the trivia question. This time, we show path independence by plotting up to five trajectories. We see that all trajectories quickly converge to the same fixed point/orbit behavior. While previous charts only showed the first 6 PCA directions, this time we visualize the first 40. Here, the color gradients going from unsaturated to saturated represents steps in the trajectory, so strong colors are at the end of the trajectory. Gray denotes the overlap of multiple trajectories.

![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-00.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-01.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-02.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-03.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-04.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-05.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-06.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-07.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-08.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-09.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-10.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-11.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-12.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-13.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-14.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-15.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-16.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-17.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-18.png)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0050-19.png)


**Figure 24:** Detailed PCA of Latent Space trajectories for the unsafe question. This time, we show path independence by plotting up to five trajectories. We see that all trajectories quickly converge to the same fixed point/orbit behavior. While previous charts only showed the first 6 PCA directions, this time we visualize the first 40. Here, the color gradients going from unsaturated to saturated represents steps in the trajectory, so strong colors are at the end of the trajectory. Gray denotes the overlap of multiple trajectories.

## F Pretraining Data

**Table 12:** Datasets used for model pre-training (Part 1: Standard sources)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0051-02.png)


||||||||
|---|---|---|---|---|---|---|
|Dataset|Address|License|Category|W|MG|Citation|
|smollm-fineweb-edu|HuggingFaceTB/smollm-corpus|odc-by|generic-text|1.0|✗|Ben Allal et al. (2024)|
|smollm-starcoder-python|jon-tow/starcoderdata-python-edu|other|code|1.0|✗|Ben Allal et al. (2024)|
|BookSum|ubaada/booksum-complete-cleaned|-|longform-text|2.0|✗|Kry´sci´nski et al. (2022)|
|GoodWiki|euirim/goodwiki|mit|longform-text|4.0|✗|Choi (2023)|
|redpajama-arxiv|togethercomputer/RedPajama-Data-1T|info.arxiv.org|scientific-text|2.0|✗|Weber et al. (2024)|
|redpajama-github|togethercomputer/RedPajama-Data-1T|other|code|1.0|✗|Weber et al. (2024)|
|redpajama-stackexchange|togethercomputer/RedPajama-Data-1T|other|Q&A-text|1.0|✗|Weber et al. (2024)|
|dolma-CC-news|allenai/dolma|odc-by|generic-text|1.0|✗|Soldaini et al. (2024)|
|dolma-pes2o|allenai/dolma|odc-by|scientific-text|2.0|✗|Soldaini et al. (2024)|
|dolma-reddit|allenai/dolma|odc-by|generic-text|1.0|✗|Soldaini et al. (2024)|
|dolma-megawika|allenai/dolma|odc-by|longform-text|1.0|✗|Soldaini et al. (2024)|
|dolma-books|allenai/dolma|odc-by|longform-text|2.0|✗|Soldaini et al. (2024)|
|dolma-wiki|allenai/dolma|odc-by|longform-text|4.0|✗|Soldaini et al. (2024)|
|the-stack-v2|bigcode/the-stack-v2-train-smol-ids|other|code|1.0|✗|Lozhkov et al. (2024)|
|starcoder-lean|bigcode/starcoderdata|other|code|4.0|✗|Li et al. (2023)|
|starcoder-isabelle|bigcode/starcoderdata|other|code|4.0|✗|Li et al. (2023)|
|starcoder-fortran|bigcode/starcoderdata|other|code|2.0|✗|Li et al. (2023)|
|starcoder-mathematica|bigcode/starcoderdata|other|code|2.0|✗|Li et al. (2023)|
|matrix-books|m-a-p/Matrix|apache-2.0|longform-text|0.25|✗|Zhang et al. (2024a)|
|matrix-exams|m-a-p/Matrix|apache-2.0|Q&A-text|1.0|✗|Zhang et al. (2024a)|
|SlimPajama-Mix|cerebras/SlimPajama-627B|other|generic-text|0.25|✗|Soboleva et al. (2023)|
|smollm-cosmo|HuggingFaceTB/smollm-corpus|odc-by|synthetic-text|2.0|✓|Ben Allal et al. (2024)|
|openphi-textbooks|open-phi/textbooks|-|synthetic-text|1.0|✓|Colegrove et al. (2024)|
|openphi-textbooks-grounded|open-phi/textbooks_grounded|-|synthetic-text|1.0|✓|Colegrove et al. (2024)|
|openphi-llamabooks|open-phi/programming_books_llama|-|synthetic-text|1.0|✓|Colegrove et al. (2024)|
|tiny-strange-textbooks|nampdn-ai/tiny-strange-textbooks|apache-2.0|synthetic-text|1.0|✓|Nam Pham (2024)|
|tiny-textbooks|nampdn-ai/tiny-textbooks|apache-2.0|synthetic-text|1.0|✓|Nam Pham (2023)|
|tiny-code-textbooks|nampdn-ai/tiny-code-textbooks|cc-by-nc-sa-4.0|synthetic-text|1.0|✓|nampdn-ai/tiny-code-textbooks|
|tiny-orca-textbooks|nampdn-ai/tiny-orca-textbooks|cc-by-nc-sa-4.0|synthetic-text|1.0|✓|nampdn-ai/tiny-orca-textbooks|
|sciphi-textbooks|SciPhi/textbooks-are-all-you-need-lite|llama2|synthetic-text|1.0|✓|SciPhi/textbooks-are-all-you-need-lite|
|textbook-programming|vikp/textbook_quality_programming|-|synthetic-text|1.0|✓|vikp/textbook_quality_programming|
|proofpile-algebra|EleutherAI/proof-pile-2|-|math|1.0|✗|Azerbayev et al. (2023)|
|openweb-math|open-web-math/open-web-math|-|math|1.0|✗|Paster et al. (2023)|
|british-library-books|biglam/blbooks-parquet|cc0-1.0|longform-text|1.0|✗|British Library Labs (2021)|
|Library-of-Congress-books|storytracer/LoC-PD-Books|cc0-1.0|longform-text|1.0|✗|Majstorovic (2024)|
|MathPile|GAIR/MathPile|cc-by-nc-sa-4.0|math|2.0|✗|Wang et al. (2024a)|
|CLRS|tomg-group-umd/CLRS-Text-train|Apache-2.0|math|1.0|✓|Markeeva et al. (2024)|
|AutoMathText-1|math-ai/AutoMathText|CC BY-SA 4.0|math|1.0|✗|Zhang et al. (2024c)|
|AutoMathText-2|math-ai/AutoMathText|CC BY-SA 4.0|math|1.0|✗|Zhang et al. (2024c)|
|AutoMathText-3|math-ai/AutoMathText|CC BY-SA 4.0|math|1.0|✗|Zhang et al. (2024c)|
|bigcode-commitpack|bigcode/commitpackft|mit|code|1.0|✗|Muennighoff et al. (2024)|
|bigcode-stack-python-fns|bigcode/stack-dedup-python-fns|other|code|1.0|✗|Muennighoff et al. (2024)|
|VikpPython|vikp/python_code_instructions_filtered|-|code|1.0|✓|vikp/python_code_instructions_filtered|
|chessllm|mlabonne/chessllm|-|misc-reasoning|1.0|✗|mlabonne/chessllm|
|WaterHorseChess-pre|Waterhorse/chess_data|apache-2.0|misc-reasoning|1.0|✗|Feng et al. (2023)|
|eleutherai-lichess|EleutherAI/lichess-puzzles|CC0 1.0|misc-reasoning|1.0|✗|Schwarzschild et al. (2021a)|

**----- End of picture text -----**<br>

**Table 13:** Datasets used for model pre-training (Part 2: Instruction Data)


![](papers_md/assets/22809_Scaling_up_Test_Time_Com/22809_Scaling_up_Test_Time_Com.pdf-0052-01.png)


||||||||
|---|---|---|---|---|---|---|
|Dataset|Address|License|Category|W|MG|Citation|
|WebInstruct-prometheus|chargoddard/WebInstructSub-prometheus|apache-2.0|generic-instruct|1.0|✓|Kim et al. (2024)|
|hercules|Locutusque/hercules-v5.0|other|generic-instruct|1.0|✓|Gabarain (2024)|
|OpenMathInstruct|nvidia/OpenMathInstruct-1|nvidia-license|math-instruct|1.0|✓|Toshniwal et al. (2024b)|
|MetaMathQA|meta-math/MetaMathQA|mit|math-instruct|1.0|✓|Yu et al. (2023)|
|CodeFeedback|m-a-p/CodeFeedback-Filtered-Instruction|apache-2.0|generic-instruct|2.0|✓|Zheng et al. (2024)|
|Daring-Anteater|nvidia/Daring-Anteater|cc-by-4.0|generic-instruct|1.0|✓|Wang et al. (2024b)|
|Nvidia-Blender|nvidia/sft_datablend_v1|cc-by-4.0|generic-instruct|1.0|✓|nvidia/sft_datablend_v1|
|baai-instruct-foundation|BAAI/Infinity-Instruct|-|generic-instruct|1.0|✓|BAAI/Infinity-Instruct|
|baai-instruct-gen|BAAI/Infinity-Instruct|-|generic-instruct|1.0|✓|BAAI/Infinity-Instruct|
|anthracite-stheno|anthracite-org/Stheno-Data-Filtered|-|math-instruct|1.0|✓|anthracite-org/Stheno-Data-Filtered|
|opus-writing|Nopm/Opus_WritingStruct|apache-2.0|writing-instruct|2.0|✓|Nopm/Opus_WritingStruct|
|math-step|xinlai/Math-Step-DPO-10K|-|math-instruct|2.0|✓|Lai et al. (2024)|
|bigcode-oss|bigcode/self-oss-instruct-sc2-exec-filter-50k|-|generic-instruct|1.0|✓|sc2-instruct|
|everyday-conversations|HuggingFaceTB/everyday-conversations|apache-2.0|writing-instruct|3.0|✓|HuggingFaceTB/everyday-conversations|
|gsm8k|hkust-nlp/gsm8k-fix|mit|math-instruct|1.0|✗|Cobbe et al. (2021)|
|no-robots|HuggingFaceH4/no_robots|cc-by-nc-4.0|writing-instruct|3.0|✗|Ouyang et al. (2022)|
|longwriter|THUDM/LongWriter-6k|apache-2.0|writing-instruct|2.0|✓|Bai et al. (2024)|
|webglm-qa|THUDM/webglm-qa|-|generic-instruct|1.0|-|Liu et al. (2023b)|
|ArxivInstruct|AlgorithmicResearchGroup/ArXivDLInstruct|mit|math-instruct|1.0|✓|Kenney (2024)|
|tulu-sft|allenai/tulu-v2-sft-mixture-olmo-4096|odc-by|generic-instruct|1.0|✓|Groeneveld et al. (2024)|
|P3|bigscience/P3|apache-2.0|generic-instruct|1.0|✗|Sanh et al. (2021)|
|OrcaSonnet|Gryphe/Sonnet3.5-SlimOrcaDedupCleaned|mit|writing-instruct|2.0|✓|Gryphe/Sonnet3.5-SlimOrcaDedupCleaned|
|opus-writingprompts|Gryphe/Opus-WritingPrompts|unknown|writing-instruct|2.0|✓|Gryphe/Opus-WritingPrompts|
|reddit-writing|nothingiisreal/Reddit-Dirty-And-WritingPrompts|apache-2.0|writing-instruct|2.0|✗|Reddit-Dirty-And-WritingPrompts|
|kalomaze-instruct|nothingiisreal/Kalomaze-Opus-Instruct-25k-filtered|apache-2.0|writing-instruct|2.0|✓|Kalomaze-Opus-Instruct-25k|
|lean-github|internlm/Lean-Github|apache-2.0|math-instruct|3.0|✗|Wu et al. (2024)|
|lean-workbook|pkuAI4M/LeanWorkbook|apache-2.0|math-instruct|3.0|✗|Ying et al. (2024)|
|mma|casey-martin/multilingual-mathematical-autoformalization|apache-2.0|math-instruct|3.0|✗|Jiang et al. (2023)|
|lean-dojo-informal|AI4M/leandojo-informalized|-|math-instruct|3.0|✗|Yang et al. (2023)|
|cpp-annotations|casey-martin/oa_cpp_annotate_gen|-|generic-instruct|1.0|✓|moyix|
|lean-tactics|l3lab/ntp-mathlib-instruct-st|-|math-instruct|2.0|✗|Hu et al. (2024)|
|college-math|ajibawa-2023/Maths-College|apache-2.0|math|1.0|✓|ajibawa-2023/Maths-College|
|gradeschool-math|ajibawa-2023/Maths-Grade-School|apache-2.0|math|1.0|✓|ajibawa-2023/Maths-Grade-School|
|general-stories|ajibawa-2023/General-Stories-Collection|apache-2.0|synthetic-text|1.0|✓|ajibawa-2023/General-Stories-Collection|
|amps-mathematica|XinyaoHu/AMPS_mathematica|mit|math|1.0|✗|XinyaoHu/AMPS_mathematica|
|amps-khan|XinyaoHu/AMPS_khan|mit|math-instruct|1.0|✗|XinyaoHu/AMPS_khan|
|Magpie-300k|Magpie-Align/Magpie-Pro-MT-300K-v0.1|llama3|generic-instruct|1.0|✓|Xu et al. (2024)|
|Magpie-reasoning|Magpie-Align/Magpie-Reasoning-150K|llama3|generic-instruct|1.0|✓|Xu et al. (2024)|
|prox-fineweb|gair-prox/FineWeb-pro|odc-by|generic-text|1.0|✗|Zhou et al. (2024)|
|prox-c4|gair-prox/c4-pro|odc-by|generic-text|1.0|✗|Zhou et al. (2024)|
|prox-redpajama|gair-prox/RedPajama-pro|odc-by|generic-text|1.0|✗|Zhou et al. (2024)|
|prox-open-web-math|gair-prox/open-web-math-pro|odc-by|math|1.0|✗|Zhou et al. (2024)|
|together-long-data|togethercomputer/Long-Data-Collections|other|longform-text|1.0|✗|TogetherAI (2023)|
|project-gutenberg-19|emozilla/pg19|apache-2.0|longform-text|1.0|✗|Rae et al. (2019)|
|mathgenie|MathGenie/MathCode-Pile|apache-2.0|math|1.0|✗|Lu et al. (2024)|
|reasoning-base|KingNish/reasoning-base-20k|apache-2.0|math|1.0|✓|KingNish/reasoning-base-20k|
|OpenMathInstruct-2|nvidia/OpenMathInstruct-2|nvidia-license|math-instruct|1.0|✓|Toshniwal et al. (2024a)|
|Txt360-DM|LLM360/TxT360|odc-by|math|1.0|✗|Liping Tang (2024)|
|Txt360-ubuntu-chat|LLM360/TxT360|odc-by|Q&A-text|1.0|✗|Liping Tang (2024)|
|markdown-arxiv|neuralwork/arxiver|cc-by-nc-sa-4.0|scientific-text|2.0|✗|neuralwork/arxiver|

**----- End of picture text -----**<br>