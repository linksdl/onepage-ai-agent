+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Go"
skill_id = "go-lang"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "云原生推理服务、goroutine/channel 并发模型"
math = false
source = "sources/content/skills/go-lang.md"
+++

# Go

> **等级**：进阶 ｜ **子领域**：编程语言 ｜ **技能 ID**：`go-lang`

## 技能概述

云原生推理服务、goroutine/channel 并发模型

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | Goals 96276a9614204d1ea000613c432d5724.md | MD |
| LLMs/llm-cookbook | Good reads e817491d84d549f886af972e0668192e.md | MD |
| LLMs/LLMs | gpt3_whats_it_good_for.pdf | PDF |
| LLMs/LLMs | Is ChatGPT A Good Translator.pdf | PDF |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | C和C++基础知识高频考点.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | C和C++进阶知识高频考点.md | MD |
| AI Basics/动手学强化学习 | Mastering Chess and Shogi by Self-Play with a
General Reinforcement Learning Algorithm.PDF | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/DL英文.pdf`（sha `702975248b91`）· 第9页

Acknowledgments
Thisbookwouldnothavebeenpossiblewithoutthecontributionsofmanypeople.
Wewouldliketothankthosewhocommentedonourproposalforthebook
andhelpedplanitscontentsandorganization: GuillaumeAlain,KyunghyunCho,
ÇağlarGülçehre,DavidKrueger,HugoLarochelle,RazvanPascanuandThomas
Rohée.
Wewouldliketothankthepeoplewhooﬀeredfeedbackonthecontentofthe
bookitself. Someoﬀeredfeedbackonmanychapters: MartínAbadi,Guillaume
Alain,IonAndroutsopoulos,FredBertsch,OlexaBilaniuk,UfukCanBiçici,Matko
Bošnjak, John Boersma, Greg Brockman, Pierre Luc Carrier, Sarath Chandar,
PawelChilinski,MarkDaoust,OlegDashevskii,LaurentDinh,StephanDreseitl,
JimFan,MiaoFan,MeireFortunato,FrédéricFrancis,NandodeFreitas,Çağlar
Gülçehre,JurgenVanGael,JavierAlonsoGarcía,JonathanHunt,GopiJeyaram,
ChingizKabytayev,LukaszKaiser,VarunKanade,AkielKhan,JohnKing,Diederik
P.Kingma,YannLeCun,RudolfMathey,MatíasMattamala,AbhinavMaurya,
Kevin Murphy, Oleg Mürk, Roman Novak, Augustus Q. Odena, Simon Pavlik,
KarlPichotta,KariPulli,TapaniRaiko,AnuragRanjan,JohannesRoith,Halis
Sak,CésarSalgado,GrigorySapunov,MikeSchuster,JulianSerban,NirShabat,
Ken Shirriﬀ, Scott Stanley, David Sussillo, Ilya Sutskever, Carles Gelada Sáez,
GrahamTaylor,ValentinTolmer,AnTran,ShubhenduTrivedi,AlexeyUmnov,
Vincent Vanhoucke, Marco Visentini-Scarzanella, David Warde-Farley, Dustin
Webb,KelvinXu,WeiXue,LiYao,ZygmuntZającandOzanÇağlayan.
We wouldalso liketo thankthose whoprovidedus withuseful feedbackon
individualchapters:
• Chapter , : YusufAkgul,Seb

### 来源：`AI Basics/DeepLearning-master/DL英文.pdf`（sha `702975248b91`）· 第10页

CONTENTS
Philippe Castonguay, Oscar Chang, Eric Fosler-Lussier, SergeyOreshkov,
IstvánPetrás,DennisPrangle,ThomasRohée,ColbyToland,Massimiliano
Tomassoli,AlessandroVitaleandBobWelland.
• Chapter , : JohnPhilipAnderson,Kai3 ProbabilityandInformationTheory
Arulkumaran,VincentDumoulin,RuiFa,StephanGouws,ArtemOboturov,
AnttiRasmus,AndreSimpelo,AlexeySurkovandVolkerTresp.
• Chapter , : Tran Lam An, Ian Fischer, and Hu4 Numerical Computation
Yuhuang.
• Chapter ,  : Dzmitry Bahdanau, Nikhil Garg,5 Machine Learning Basics
MakotoOtsuka,Bob Pepin, PhilipPopien,EmmanuelRayner, Kee-Bong
Song,ZhengSunandAndyWu.
• Chapter ,6 DeepFeedforwardNetworks: UrielBerdugo,FabrizioBottarel,
ElizabethBurl,IshanDurugkar,JeﬀHlywa,JongWookKim,DavidKrueger
andAdityaKumarPraharaj.
• Chapter , : InkyuLee,SunilMohanand7 RegularizationforDeepLearning
JoshuaSalisbury.
• Chapter ,8 Optimization for Training Deep Models: Marcel Ackermann,
RowelAtienza,AndrewBrock,TeganMaharaj,JamesMartensandKlaus
Strobl.
• Chapter ,9 ConvolutionalNetworks: MartínArjovsky,EugeneBrevdo,Eric
Jensen,AsifullahKhan,MehdiMirza,AlexPaino,EddiePierce,Marjorie
Sayer,RyanStoutandWentaoWu.
• Chapter ,10 Sequence Modeling: Recurrent and Recursive Nets: Gökçen
Eraslan,StevenHickson,RazvanPascanu,LorenzovonRitter,RuiRodrigues,
MihaelaRosca,DmitriySerdyuk,DongyuShiandKaiyuYang.
• Chapter , : DanielBeckstein.11 Practicalmethodology
• Chapter , : GeorgeDahlandRibanaRoscher.12 Applications
• Chapter , : KunalGhosh.15 RepresentationLearning
• Chapt

### 来源：`AI Basics/DeepLearning-master/DL英文.pdf`（sha `702975248b91`）· 第11页

CONTENTS
• Chapter ,20 Deep Generative Models: Nicolas Chapados, Daniel Galvez,
WenmingMa,FadyMedhat,ShakirMohamedandGrégoireMontavon.
• Bibliography: LeslieN.Smith.
Wealsowanttothankthosewhoallowedustoreproduceimages,ﬁguresor
datafromtheirpublications. Weindicatetheircontributionsintheﬁgurecaptions
throughoutthetext.
We would like to thank Ian’s wife Daniela Flori Goodfellow for patiently
supportingIanduringthewritingofthebookaswellasforhelpwithproofreading.
We wouldliketothank theGoogleBrainteamfor providinganintellectual
environmentwhereIancoulddevoteatremendousamountoftimetowritingthis
bookandreceivefeedbackandguidancefromcolleagues. Wewouldespeciallylike
to thank Ian’s former manager, Greg Corrado, and his currentmanager, Samy
Bengio,fortheirsupportofthisproject. Finally,wewouldliketothankGeoﬀrey
Hintonforencouragementwhenwritingwasdiﬃcult.
x

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/David Silver/control.pdf`（sha `30a12502c8dc`）· 第4页

Lecture 5: Model-Free Control
Introduction
Uses of Model-Free Control
Some example problems that can be modelled as MDPs
Elevator
Parallel Parking
Ship Steering
Bioreactor
Helicopter
Aeroplane Logistics
Robocup Soccer
Quake
Portfolio management
Protein Folding
Robot walking
Game of Go
For most of these problems, either:
MDP model is unknown, but experience can be sampled
MDP model is known, but is too big to use, except by samples
Model-free control can solve these problems

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/David Silver/dyna.pdf`（sha `76c068b6e007`）· 第13页

Lecture 8: Integrating Learning and Planning
Model-Based Reinforcement Learning
Learning a Model
Model Learning
Goal: estimate model Mη from experience {S1, A1, R2,..., ST }
This is a supervised learning problem
S1, A1 → R2, S2
S2, A2 → R3, S3
...
ST −1, AT −1 → RT , ST
Learning s, a → r is a regression problem
Learning s, a → s′ is a density estimation problem
Pick loss function, e.g. mean-squared error, KL divergence, ...
Find parameters η that minimise empirical loss

