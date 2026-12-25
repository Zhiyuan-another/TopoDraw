# TopoDraw Language Specification (v2.0)

> **Document Status**: Normative Engineering Specification (v2.0 — Route A Generalizable Topology Language)  
> **Reference Implementation Stack**: Python 3.11+ & Lark (`parser="lalr", lexer="contextual"`)  
> **Target Audience**: Parser Engineers (Python + Lark), Static Analyzer & IR Lowering Engineers, Geometric Realization & HLR/Vector Rendering Backend Engineers  
> **Core Principle**: *Valid-LaTeX-is-Valid-Topo* — Compositional Topology, Generalizable Geometry, and Decoupled Styling across a three-stage compiler pipeline with Zero Case Templates and Zero Knot/Link Catalogs.

---

## 1. 设计哲学与架构映射 (Design Philosophy & Architecture)

**TopoDraw v2.0 (Route A)** 面向低维与几何拓扑学研究与出版制图，采用“语义—几何—样式严格解耦”的三层编译架构。与 v1.1 依赖高层定理宏（如 `\DeformationRetract`、`\Cover`、`\Attach`、`\Quotient`、`\Knot[type=...]`、`\Link[type=...]`）与内置模板/纽结目录不同，**v2.0 彻底移除一切案例专属模板、纽结目录表与相机特判**，由 **6 大正交、真正可泛化的底层引擎**统一驱动：

1. **声明式空间-拓扑约束块（`\begin{construct} ... \end{construct}`）**：用通用原语与 11 个通用空间/拓扑约束谓词表达任意嵌套、相切、穿环、链结、经盘截切与避障 1-胞腔构型。
2. **类 CW 胞腔积木拼装（`\begin{assemble} ... \end{assemble}`）**：按 0/1/2/3-骨架以乐高方式组合平面块、曲面块、花束边界块、同伦配边与三维胞腔，并在编译期执行精确的 Stiefel–Whitney 可定向性校验（$w_1 = 0$）与 3-胞腔闭合性检查。
3. **通用有限多重图增厚曲面与覆叠图引擎**：将任意有限连通多重图 $G=(V,E)$ 与任意单值置换覆叠图 $\widetilde{G}$ 经 3D 布局 + $C^2$ SDF Dual Surface Nets 转化为精确亏格 $g = |E| - |V| + 1$ 的光滑可定向曲面 $\partial N(G) \cong \Sigma_g$。
4. **零目录一维纽结、环链与 Artin 辫群**：支持任意 $(p,q)$ 环面结/链、任意 $n$-股 Artin 辫词、通用 3D Alexander 闭辫 `\BraidClosure`（含弹性绳长松弛）、镜像 `\Mirror` 与通用一维连通和 $K_1 \# K_2$。
5. **组合曲面、$SL(2,\mathbb{Z})$ 测地格剖分、基本多边形与通用 Möller 自交提取**：支持任意 $\Sigma_{g,b}$ 裤子分解、Dehn 扭转代数、剪切环面三角剖分、任意基本多边形粘合词以及无特判的机械三角形-三角形自交提取。
6. **纯几何驱动的自动相机与风格解耦矢量渲染器**：仅根据三维几何（轮廓投影面积、锚点分离度、3D 纵横比）自动打分优化视角，全部示例零修改即可在 `modern_shaded`、`immersion_xray`、`hatcher_bw` 三大全局内置预设之间自由切换。

### 1.1 三层编译管线与边界

```mermaid
flowchart LR
    subgraph L1["Stage 1: Front-End & Topological Layer"]
        SRC["LaTeX-Native Source\n(.tex: topodraw / construct /\nassemble / topofigure)"]
        LEX["Mode-Aware Lexer\n+ LaTeX Normalizer\n(E100-E103, E301-E302)"]
        AST["Typed AST"]
        CHK["Static Type, Constraint\n& Cell-Complex Checker\n(E104, E200-E232)"]
        LOW["Compositional AST-to-IR\nLowering"]
        SRC --> LEX --> AST --> CHK --> LOW
    end

    subgraph IR["Contract Boundary: Zero-3D Topological IR"]
        TIR["Topological IR (TIR v2.0)\nPantsGraph / Sign-HalfEdge / LatticeQuotient /\nHandleGraph / ConstraintAssembly / CellComplex /\nDehn-Thurston / Braid / KnotLink / PD-Code"]
    end

    subgraph L2["Stage 2: 6 General Geometric Engines"]
        SURF["Analytic / C2 SDF Surfaces,\nHandleGraph SDF & Geodesic Flow"]
        CONS["Continuous Spatial-Topological\nConstraint Solver"]
        CELL["CW Cellular Building-Block\nRealization Engine"]
        KNOT["3D Braid Closures, Knots\n& Moller SelfInt"]
        OPT["Geometry-Driven Auto-Camera\nEnergy Optimizer"]
        SURF --> OPT
        CONS --> OPT
        CELL --> OPT
        KNOT --> OPT
    end

    subgraph L3["Stage 3 & 4: Style, HLR & Export Layer"]
        STYLE[".style Global Presets\n(modern_shaded / immersion_xray /\nhatcher_bw)"]
        HLR["2.5D/3D Hybrid Renderer:\nPhong+AO / X-Ray Glass / Sub-Tri Silhouettes /\n5-Step HLR / Crossing White-Gaps"]
        OUT["Publication Output\n(SVG+TeX / TikZ / PDF / PNG)"]
        OPT --> HLR --> OUT
        STYLE --> HLR
    end

    LOW --> TIR
    TIR --> SURF
    TIR --> CONS
    TIR --> CELL
    TIR --> KNOT
```

### 1.2 三者职责边界与数据流契约

| 层级 | 输入 | 核心产物 | 允许出现的信息 | 严禁出现的信息 |
| :--- | :--- | :--- | :--- | :--- |
| **源语言层** (`topodraw` / `construct` / `assemble` / `topofigure`) | `.tex` 源码 | 强类型 AST | 拓扑流形、连通和、切粘手术、曲线、映射类、多重图与覆叠置换、空间约束谓词、0/1/2/3-胞腔骨架、语义角色 (`role`/`tag`)、面板与箭头结构 | 3D 坐标 $(x,y,z)$、颜色、线宽、虚实、光照、阴影、相机角度 |
| **组合拓扑 IR 层** (TIR v2.0) | 验证通过的 AST | 标准化 TIR JSON (`ir_version="2.0"`) | 裤子分解图 (PDG)、带定向翻转标记的半边网格 (Sign-HalfEdge)、环面商格矩阵、多重图 `HandleGraphSpec`、Dehn–Thurston 坐标、空间约束图 `IRConstraintAssembly`、胞腔复形 `IRCellComplex`、骨架视图 `IRSkeletonView`、辫词、PD Code、拓扑不变量 | 任何欧氏 3D 顶点缓冲、屏幕投影坐标、RGB 颜色或像素宽度 |
| **样式层** (`.style`) | TIR + 几何特征图元 | 矢量/混合渲染输出 (SVG / TikZ / PDF / PNG) | 特征线选择器、HLR 可见性伪状态 (`:visible`/`:hidden`)、交叉点白缝 (`gap_width`)、表面着色模型 (`flat`/`smooth_phong`)、半透明壳体与内部隔面材质、相机能耗权重、顶点描边 | 修改拓扑连通性、增删流形边界或改变曲线同痕类 |

### 1.3 双模式 LaTeX 编译闭环

同一份 `\begin{topodraw}`、`\begin{construct}`、`\begin{assemble}` 或 `\begin{topofigure}` 代码在 LaTeX 文档中支持两种无缝模式（通过 `\usepackage[mode=...]{topodraw}` 控制）：

1. **`mode=source`（纯 LaTeX 数学排版模式）**：`latex/topodraw.sty` 将 `topodraw`、`construct`、`assemble` 与 `panel` 展开为标准 `aligned` 数学公式块与标题框，全部拓扑算子、空间约束谓词与胞腔积木原语由 `\NewDocumentCommand` 排版为出版级数学公式，供论文审稿、源码附录或教学讲义直接阅读，完全不依赖 Python。
2. **`mode=render`（图形编译模式）**：`latex/topodraw.sty` 自动定位 `.topodraw-cache/\jobname-fig<N>.tex` 预编译 TikZ 缓存并原位插入文档；若缓存缺失且启用了 `--shell-escape`，则即时写出 `.src.tex` 并通过 `\write18` 调用 `topodrawc render ... --format tikz` 生成矢量图形。离线论文编译推荐使用 `topodrawc precompile paper.tex`。

---

## 2. 词法规范 (Lexical Specification)

TopoDraw 词法分析器采用**双态上下文词法（Dual-Mode Contextual Lexing）**（Lark `parser="lalr", lexer="contextual"`）：
- **`MATH_MODE`（默认态）**：扫描 `topodraw`、`construct`、`assemble` 与 `panel` 环境体中的数学表达式与约束语句。
- **`OPT_MODE`（选项态）**：在 `\begin{...}[`、`OP_MACRO[`、`CONSTRAINT_MACRO[` 或 `VIEW_MACRO[` 之后进入，直至配对的 `]` 退出；专门解析 `key=value` 列表与平衡花括号 `{...}` 富文本。

### 2.1 保留字与内置宏分类（零 TeX 原语冲突）

所有内置命令均经 TeX/LaTeX2e/`amsmath`/`amssymb`/`mathtools`/`tikz` 原语冲突审计（TeX Live 2025 零冲突）。**严禁**使用或重定义 `\show`、`\def`、`\let`、`\box`、`\copy`、`\span`、`\loop`、`\line`、`\circle`、`\vector`、`\mark`、`\split`、`\input`、`\read`、`\write` 以及 `amssymb` 的 `\Cap`/`\Cup` 等保留命令。

| 词法类别 (Token Class) | 保留宏 / 关键字 | LaTeX 排版展开 (`mode=source`) |
| :--- | :--- | :--- |
| **环境定界符** | `\begin{topodraw}`, `\end{topodraw}`, `\begin{construct}`, `\end{construct}`, `\begin{assemble}`, `\end{assemble}`, `\begin{topofigure}`, `\end{topofigure}`, `\begin{panel}`, `\end{panel}` | 数学对齐块 / 构造块 / 拼装块 / 多面板容器 |
| **空间与流形符号 (`BB_SYMBOL` / `SIGMA_SYMBOL`)** | `\mathbb{R}`, `\mathbb{S}`, `\mathbb{T}`, `\mathbb{D}`, `\mathbb{B}`, `\mathbb{I}`, `\mathbb{K}`, `\mathbb{M}`, `\mathbb{R}P`（及 `\mathbb{RP}`, `\mathbb{R}\mathrm{P}`）, `\Sigma` | 原生 `amssymb` / `amsmath` 排版 |
| **基础流形与手术原语 (`OP_MACRO`)** | `\Point`, `\Points`, `\Arc`, `\Disk`, `\Annulus`, `\Pants`, `\KleinBottle`, `\MobiusBand`, `\Polygon`, `\PantsGraph`, `\Glue`, `\Cut`, `\CapDisk`, `\Puncture`, `\Surgery` | `\mathop{\mathrm{...}}\nolimits` |
| **图增厚与覆叠图引擎 (`OP_MACRO`)** | `\Graph`, `\CoveringGraph`, `\Thickening`, `\EdgeLoop` | `\mathop{\mathrm{...}}\nolimits` |
| **曲线、映射类与测地流 (`OP_MACRO`)** | `\Meridian`, `\Longitude`, `\Equator`, `\Waist`, `\Cuff`, `\Bridge`, `\Core`, `\Curve`, `\Dehn`, `\Geodesic`, `\Relax` | `\Dehn` $\mapsto T$；其余 `\mathop{\mathrm{...}}\nolimits` |
| **剖分与曲面图 (`OP_MACRO`)** | `\Triangulate`, `\LatticeTriangulate`, `\GeodesicMesh`, `\DualGraph`, `\SurfaceGraph`, `\Vertices`, `\Edges`, `\Faces` | `\mathop{\mathrm{...}}\nolimits` |
| **零目录一维结/链与辫 (`OP_MACRO`)** | `\TorusKnot`, `\TorusLink`, `\Braid`, `\BraidClosure`, `\Mirror` | `\mathop{\mathrm{...}}\nolimits` |
| **三维实现与平面图 (`OP_MACRO`)** | `\Embed`, `\Immerse`, `\SelfInt`, `\PlanarDiagram` | `\mathop{\mathrm{...}}\nolimits` |
| **类 CW 胞腔积木原语 (`OP_MACRO`)** | `\Vertex`, `\Edge`, `\Loop`, `\Tri`, `\Quad`, `\Face`, `\FlatDisk`, `\Dome`, `\Cone`, `\Strip`, `\Saddle`, `\Tube`, `\Cylinder`, `\Arch`, `\WedgeCap`, `\WedgeDome`, `\Homotopy`, `\PinchTube`, `\Hub`, `\Patch`, `\Plate`, `\Solid`, `\Ball`, `\Skeleton`（并复用 `\Point`, `\Arc`, `\Disk`, `\Annulus`, `\Pants`） | `\mathop{\mathrm{...}}\nolimits` |
| **空间-拓扑约束谓词 (`CONSTRAINT_MACRO`)** | `\Inside`, `\Outside`, `\Disjoint`, `\Tangent`, `\On`, `\Pin`, `\Connect`, `\CoreIn`, `\Thread`, `\Link`, `\MeridianCut` | `\mathop{\mathrm{...}}\nolimits` |
| **视图与语义指令 (`VIEW_MACRO`)** | `\Render`, `\Annotate`, `\Focus`, `\Export`, `\Arrow` | `\mathop{\mathrm{...}}\nolimits`（附可选 `[...]` 标注） |
| **静态类型名称 (`TYPE_MACRO`)** | `\Manifold`, `\Assembly`, `\CellComplex`, `\CurveManifold`, `\Surface`, `\SimpleClosedCurve`, `\TwoSidedCurve`, `\OneSidedCurve`, `\SpatialGraph`, `\Triangulation` | `\mathsf{...}` |
| **二元 / 前缀运算符** | `\coloneqq`, `:=`, `\#`, `\conn`, `\setminus`, `\sqcup`, `\amalg`, `\vee`, `\times`, `\circ`, `\partial`, `\sim`, `\in`, `:` | 原生 `amsmath` / `mathtools` 符号 |

> [!NOTE]
> **从 v1.1 迁移到 v2.0 的已移除宏**：v2.0 移除了依赖硬编码模板或目录表的 v1.1 高层宏 `\Knot`、`\Link[type=...]`、`\Spine`、`\DeformationRetract`、`\Cover`、`\Lift`、`\Attach`、`\Quotient`、`\MeridianDisk`、`\MinimalCrossing` 与 `\CWComplex`，分别由以下可泛化原语替代：
> - 纽结与环链 $\to$ `\TorusKnot` / `\TorusLink` / `\Braid` + `\BraidClosure` / `\Mirror` / `\#`
> - 补空间形变收缩与 CW 同伦序列 $\to$ `\begin{construct} ... \end{construct}`（11 个通用空间约束谓词）
> - 覆叠空间与环柄曲面 $\to$ `\Graph` + `\CoveringGraph` + `\Thickening` + `\EdgeLoop`
> - 显式胞腔粘接与高维复形 $\to$ `\begin{assemble} ... \end{assemble}`（0/1/2/3-骨架积木 + `\Skeleton`）

### 2.2 LaTeX 符号归一化映射表

| 源码写法（所有等价变体） | 归一化 Token | Canonical 语义 |
| :--- | :--- | :--- |
| `\coloneqq`, `:=` | `ASSIGN` | 不可变拓扑对象绑定（支持多左值 `A, B \coloneqq \mathbb{S}^2`） |
| `\#`, `\conn` | `OP_CONN` | 流形 / 纽结连通和 (Connected Sum) |
| `\setminus` | `OP_SETMINUS` | 补空间 / 集合差（**禁止**裸 `\`，触发 `E101`） |
| `\sqcup`, `\amalg` | `OP_DISJOINT` | 流形不交并 (Disjoint Union) |
| `\vee` | `OP_WEDGE` | `assemble` 内 1-骨架花束 `S^1 \vee \dots` / `a \vee b` 或拓扑楔和 |
| `\times` | `OP_TIMES` | 笛卡尔乘积流形 |
| `\circ` | `OP_COMPOSE` | 映射类复合 |
| `\partial` | `KW_PARTIAL` | 边界提取算子（含 `\partial_i`） |
| `\sim` | `OP_EQUIV` | 粘合等价关系 |
| `\in`, `:`（仅在绑定类型注解中） | `TYPE_COLON` | 静态类型注解 |
| `\mathbb{R}P`, `\mathbb{RP}`, `\mathbb{R}\mathrm{P}` | `BB_SYMBOL` | 实射影空间基符号（配合 `^2` 得 $\mathbb{R}P^2$） |
| `\mathbb{D}`, `\mathbb{B}`, `\Disk` | `BB_SYMBOL` / `OP_MACRO` | 闭圆盘（`\mathbb{D}^2` / `\Disk`）或闭球（`\mathbb{B}^3`） |
| `\KleinBottle`, `\mathbb{K}` | `OP_MACRO` / `BB_SYMBOL` | 抽象克莱因瓶 $N_{2,0}$ |
| `\MobiusBand`, `\mathbb{M}` | `OP_MACRO` / `BB_SYMBOL` | 抽象莫比乌斯带 $N_{1,1}$ |
| `\text{...}`, `\mathrm{...}` | `TEXT_LIT` | 标识符语义下标标签或数学标注文本 |
| `\\`, `;` | `STMT_SEP` | 语句结束符 |
| `&` | *(Trivia / Ignored)* | LaTeX `aligned` 列对齐符（零语义影响） |
| `%[^\r\n]*` | *(Comment / Ignored)* | LaTeX 行注释 |

### 2.3 标识符规则与结构化符号键 (SymbolKey)

在 `MATH_MODE` 中，标识符严格遵循 LaTeX 数学变量惯例，**禁止**出现裸 `snake_case`（如 `G_tet` 必须写作 `G_{\text{tet}}`）：

- **基础标识符 (`IDENT_BASE`)**：
  1. 单拉丁字母：`[A-Za-z]`
  2. 大小写希腊字母宏：`\alpha`, `\beta`, `\gamma`, `\Gamma`, `\delta`, `\Delta`, `\epsilon`, `\varepsilon`, `\zeta`, `\eta`, `\theta`, `\Theta`, `\vartheta`, `\iota`, `\kappa`, `\lambda`, `\Lambda`, `\mu`, `\nu`, `\xi`, `\Xi`, `\pi`, `\Pi`, `\rho`, `\sigma`, `\tau`, `\upsilon`, `\Upsilon`, `\phi`, `\Phi`, `\varphi`, `\chi`, `\psi`, `\Psi`, `\omega`, `\Omega`（`\Sigma` 专用于曲面族 $\Sigma_{g,b}$）
  3. 修饰单字母宏：`\mathcal{[A-Z]}`、`\mathscr{[A-Z]}`、`\mathfrak{[A-Za-z]}`、`\widetilde{[A-Za-z]}`、`\widehat{[A-Za-z]}`、`\tilde{[A-Za-z]}`、`\bar{[A-Za-z]}`（如 `\widetilde{G}_5`、`\widetilde{S}_{11}`、`\mathcal{T}_{\text{geo}}`）
- **撇号与多左值绑定**：
  - 允许 `S'`、`\alpha_1'` 等撇号写法，禁止 `\beta'^2`（触发 `E103`）。
  - **v2.0 新增多左值绑定（`lvalue_list`）**：支持 `S_1, S_2 \coloneqq \mathbb{S}^2`、`c_1, c_2, c_3 \coloneqq \mathbb{S}^1`、`v_1, v_2, v_3, v_4 \coloneqq \Vertex`，为每个目标符号独立分配并绑定同类型的独立拓扑实例（在 `construct` 和 `assemble` 中极大提升可读性）。
- **下标与 Canonical `SymbolKey` 归一化**：
  - 未加花括号的 `SINGLE_SCRIPT_ATOM` 仅允许单个数字、单个拉丁字母或单个希腊字母宏；多字符下标必须加 `{...}`（否则报错 `E102`）。
  - 绑定归一化为 `SymbolKey(base, sub, primes)`，例如 `G_{\text{tet}}` $\mapsto$ `SymbolKey("G", "text:tet", 0)`，`\alpha_1'` $\mapsto$ `SymbolKey("\\alpha", "1", 1)`。

### 2.4 注释、对齐、换行与防 LaTeX 宏冲突机制

1. **禁用裸保留字符**：禁用裸 `#`（用 `\#` 或 `\conn`）、裸 `\`（用 `\setminus`，否则触发 `E101`）、裸 `{}` 作集合或代码块（集合用 `\{ ... \}`，作用域用 `\begin{...} ... \end{...}`）。
2. **`[...]` 选项下划线免疫**：`topodraw.sty` 通过 `xparse` + `pgfkeys` 捕获 `[...]` 可选参数，在 `mode=source` 中用 `\texttt{\scriptsize\detokenize{#1}}` 渲染选项角标，确保 `model=figure_8`、`role=emphasis` 等 `snake_case` 选项零报错。
3. **Dehn Twist 唯一规范写法 `\Dehn_{\alpha}^{k}(\beta)`**：继续禁止裸 `T_{\alpha}(\beta)` 简写（触发 `E104`），但在 `mode=source` 中 `\Dehn` 仍原生排版为经典 Farb–Margalit 记号 $T_{\alpha}^{k}(\beta)$。
4. **`mode=render` 原文零展开摘取**：`topodraw.sty` 通过 `\detokenize` 原样写出环境体（`cli.py` 的 `_normalize_detokenized_tex()` 自动修正控制字与 `{` 间插入的空格），杜绝 TeX 宏展开污染。
5. **平衡花括号透传**：`BRACED_TEXT`（用于 `title={...}`、`caption={...}`、`name={...}`、`perm={...}`）与 `TEXT_LIT`（`\text{...}`、`\mathrm{...}`）支持最多 3 层嵌套花括号，内部允许完整 LaTeX 数学片段。

---

## 3. 完整非左递归 EBNF 文法 (Complete Non-Left-Recursive EBNF)

本文法与参考实现 [`topodraw/grammar/topodraw.lark`](../topodraw/grammar/topodraw.lark) 及 [`topodraw/grammar/style.lark`](../topodraw/grammar/style.lark) 100% 同步，满足无左递归、显式优先级分层与 Lark LALR(1) + Contextual Lexer 零冲突。

### 3.1 主语言文法 (`topodraw` / `construct` / `assemble` / `topofigure` / `panel`)

```ebnf
(* ========================================================================== *)
(* 1. Top-Level Compilation Units (TopoDraw v2.0)                             *)
(* ========================================================================== *)

start           ::= unit+ EOF ;

unit            ::= topodraw_block
                  | construct_block
                  | assemble_block
                  | topofigure_block ;

topodraw_block  ::= "\begin{topodraw}"  opt_clause? stmt_list? "\end{topodraw}" ;
construct_block ::= "\begin{construct}" opt_clause? stmt_list? "\end{construct}" ;
assemble_block  ::= "\begin{assemble}"  opt_clause? stmt_list? "\end{assemble}" ;

topofigure_block
                ::= "\begin{topofigure}" opt_clause?
                    shared_block*
                    panel_block+
                    "\end{topofigure}" ;

shared_block    ::= topodraw_block
                  | construct_block
                  | assemble_block ;

panel_block     ::= "\begin{panel}" opt_clause? stmt_list? "\end{panel}" ;

(* ========================================================================== *)
(* 2. Option Clauses (Contextual OPT_MODE)                                    *)
(* ========================================================================== *)

opt_clause      ::= "[" opt_list? "]" ;
opt_list        ::= opt_item ( "," opt_item )* ","? ;
opt_item        ::= OPT_KEY ( "=" opt_val )? ;
opt_val         ::= BRACED_TEXT
                  | OPT_ATOM ;

(* ========================================================================== *)
(* 3. Statements (Directives, Spatial Constraints & Multi-Target Bindings)    *)
(* ========================================================================== *)

stmt_list       ::= stmt ( STMT_SEP stmt )* STMT_SEP? ;

stmt            ::= directive_stmt
                  | constraint_stmt
                  | binding_stmt ;

directive_stmt  ::= VIEW_MACRO       opt_clause? "(" arg_list? ")" ;
constraint_stmt ::= CONSTRAINT_MACRO opt_clause? "(" arg_list? ")" ;

binding_stmt    ::= lvalue_list type_annot? ASSIGN expr ;

lvalue_list     ::= lvalue ( "," lvalue )* ;

lvalue          ::= IDENT_BASE ( PRIME+ ( "_" script_arg )?
                               | "_" script_arg PRIME* )? ;

type_annot      ::= TYPE_COLON type_expr ;

type_expr       ::= TYPE_MACRO ( "\langle" type_arg_list "\rangle"
                               | "(" type_arg_list ")" )? ;
type_arg_list   ::= type_arg ( "," type_arg )* ;
type_arg        ::= type_expr | expr ;

(* ========================================================================== *)
(* 4. Expressions (Strict Precedence Climbing, Zero Left Recursion)           *)
(*    Lowest -> Highest:                                                      *)
(*    \sim < \setminus < \#,\sqcup,\vee < \times < \circ < Unary < Postfix    *)
(* ========================================================================== *)

expr            ::= equiv_expr ;
equiv_expr      ::= diff_expr ( OP_EQUIV diff_expr )* ;
diff_expr       ::= sum_expr  ( OP_SETMINUS sum_expr )* ;
sum_expr        ::= prod_expr ( ( OP_CONN | OP_DISJOINT | OP_WEDGE ) prod_expr )* ;
prod_expr       ::= comp_expr ( OP_TIMES comp_expr )* ;
comp_expr       ::= unary_expr ( OP_COMPOSE unary_expr )* ;

unary_expr      ::= "-" unary_expr
                  | KW_PARTIAL "_" script_arg unary_expr
                  | KW_PARTIAL unary_expr
                  | postfix_expr ;

postfix_expr    ::= primary postfix_op* ;
postfix_op      ::= "_" script_arg
                  | "^" script_arg
                  | PRIME
                  | "(" arg_list? ")"
                  | "\langle" arg_list "\rangle" ;

primary         ::= OP_MACRO opt_clause?
                  | BB_SYMBOL
                  | SIGMA_SYMBOL
                  | IDENT_BASE
                  | NUMBER
                  | TEXT_LIT
                  | "\{" arg_list? "\}"
                  | "\langle" arg_list "\rangle"
                  | "[" expr "," expr "]"
                  | "(" expr "," arg_list ")"
                  | "(" expr ")" ;

arg_list        ::= expr ( "," expr )* ;

script_arg      ::= "{" arg_list "}"
                  | SINGLE_SCRIPT_ATOM ;

(* ========================================================================== *)
(* 5. Lexical Terminals (Longest-Match Priority Order)                        *)
(* ========================================================================== *)

STMT_SEP        ::= "\\\\" | ";" ;
ASSIGN          ::= "\coloneqq" | ":=" ;
TYPE_COLON      ::= "\in" | ":" ;
OP_EQUIV        ::= "\sim" ;
OP_SETMINUS     ::= "\setminus" ;
OP_CONN         ::= "\#" | "\conn" ;
OP_DISJOINT     ::= "\sqcup" | "\amalg" ;
OP_WEDGE        ::= "\vee" ;
OP_TIMES        ::= "\times" ;
OP_COMPOSE      ::= "\circ" ;
KW_PARTIAL      ::= "\partial" ;

BB_SYMBOL       ::= "\mathbb{R}\mathrm{P}" | "\mathbb{RP}" | "\mathbb{R}P"
                  | "\mathbb{" [RSTDBIKM] "}" ;
SIGMA_SYMBOL    ::= "\Sigma" ;

OP_MACRO        ::= "\LatticeTriangulate" | "\CoveringGraph" | "\PlanarDiagram"
                  | "\BraidClosure"       | "\GeodesicMesh"  | "\SurfaceGraph"
                  | "\KleinBottle"        | "\Triangulate"   | "\MobiusBand"
                  | "\PantsGraph"         | "\Thickening"    | "\DualGraph"
                  | "\TorusKnot"          | "\TorusLink"     | "\Longitude"
                  | "\WedgeDome"          | "\PinchTube"     | "\Meridian"
                  | "\Puncture"           | "\Geodesic"      | "\Vertices"
                  | "\EdgeLoop"           | "\Cylinder"      | "\FlatDisk"
                  | "\Skeleton"           | "\WedgeCap"      | "\Homotopy"
                  | "\CapDisk"            | "\Annulus"       | "\Equator"
                  | "\Immerse"            | "\Polygon"       | "\Surgery"
                  | "\SelfInt"            | "\Bridge"        | "\Mirror"
                  | "\Points"             | "\Vertex"        | "\Saddle"
                  | "\Braid"              | "\Embed"         | "\Edges"
                  | "\Faces"              | "\Graph"         | "\Pants"
                  | "\Point"              | "\Relax"         | "\Waist"
                  | "\Curve"              | "\Strip"         | "\Solid"
                  | "\Patch"              | "\Plate"         | "\Core"
                  | "\Cuff"               | "\Dehn"          | "\Disk"
                  | "\Glue"               | "\Dome"          | "\Cone"
                  | "\Tube"               | "\Arch"          | "\Quad"
                  | "\Face"               | "\Loop"          | "\Edge"
                  | "\Ball"               | "\Arc"           | "\Cut"
                  | "\Tri"                | "\Hub" ;

CONSTRAINT_MACRO ::= "\MeridianCut" | "\Disjoint" | "\Tangent" | "\Outside"
                   | "\Connect"     | "\Inside"   | "\CoreIn"  | "\Thread"
                   | "\Link"        | "\Pin"      | "\On" ;

VIEW_MACRO      ::= "\Annotate" | "\Render" | "\Export" | "\Focus" | "\Arrow" ;

TYPE_MACRO      ::= "\SimpleClosedCurve" | "\TwoSidedCurve" | "\OneSidedCurve"
                  | "\CurveManifold"     | "\Triangulation" | "\SpatialGraph"
                  | "\CellComplex"       | "\Assembly"      | "\Manifold"
                  | "\Surface" ;

IDENT_BASE      ::= ( "\mathcal{" [A-Z] "}" )
                  | ( "\mathscr{" [A-Z] "}" )
                  | ( "\mathfrak{" [A-Za-z] "}" )
                  | ( "\" ( "widetilde" | "widehat" | "tilde" | "bar" ) "{" [A-Za-z] "}" )
                  | GREEK_MACRO
                  | [A-Za-z] ;

SINGLE_SCRIPT_ATOM ::= GREEK_MACRO | [A-Za-z0-9] ;
NUMBER          ::= [0-9]+ ( "." [0-9]+ )? ;
TEXT_LIT        ::= ( "\text" | "\mathrm" ) BRACED_TEXT ;

(* OPT_MODE terminals *)
OPT_KEY         ::= [A-Za-z] [A-Za-z0-9_-]* ;
OPT_ATOM        ::= "-"? [A-Za-z0-9_./-]+ ;
BRACED_TEXT     ::= "{" ( [^{}] | "{" ( [^{}] | "{" [^{}]* "}" )* "}" )* "}" ;

%ignore         ::= [ \t\r\n]+ | "&" | "%" [^\r\n]* ;
```

### 3.2 独立样式层文法 (`.style` Stylesheet EBNF)

对应 [`topodraw/grammar/style.lark`](../topodraw/grammar/style.lark)：

```ebnf
start           ::= ( import_stmt | preset_block | style_rule )* EOF ;

import_stmt     ::= "@import" STRING_LIT ";" ;

preset_block    ::= "@preset" STYLE_IDENT ( "extends" STYLE_IDENT )?
                    "{" style_rule* "}" ;

style_rule      ::= selector_list "{" decl* "}" ;
selector_list   ::= selector ( "," selector )* ;
selector        ::= selector_path attr_filter* pseudo_state* ;
selector_path   ::= STYLE_IDENT ( "." STYLE_IDENT )* ;

attr_filter     ::= "[" STYLE_IDENT "=" ( STRING_LIT | LATEX_REF | STYLE_IDENT ) "]" ;
pseudo_state    ::= ":" STYLE_IDENT ;

decl            ::= STYLE_IDENT ":" prop_val_list ";" ;
prop_val_list   ::= prop_val ( "," prop_val )* ;
prop_val        ::= STYLE_IDENT "(" prop_val_list? ")"
                  | COLOR_HEX | DIMENSION | STYLE_NUMBER | STRING_LIT | STYLE_IDENT ;

COLOR_HEX       ::= "#" ( [0-9A-Fa-f]{8} | [0-9A-Fa-f]{6} | [0-9A-Fa-f]{3} ) ;
DIMENSION       ::= "-"? [0-9]+ ( "." [0-9]+ )? ( "pt" | "px" | "mm" | "em" | "%" | "deg" ) ;
STYLE_NUMBER    ::= "-"? [0-9]+ ( "." [0-9]+ )? ;
LATEX_REF       ::= "\\" [A-Za-z]+ ( "_" ( "{" [^}]+ "}" | [A-Za-z0-9] ) )? ;
STRING_LIT      ::= "\"" ( "\\" . | [^"\\] )* "\"" ;
STYLE_IDENT     ::= [A-Za-z_] [A-Za-z0-9_-]* ;
%ignore         ::= [ \t\r\n]+ | "//" [^\r\n]* | "/*" .*? "*/" ;
```

---

## 4. 静态拓扑类型系统与检查规则 (Static Topological Type System)

TopoDraw v2.0 的静态检查器由 [`topodraw/typesys.py`](../topodraw/typesys.py) 与 [`topodraw/cell_analysis.py`](../topodraw/cell_analysis.py) 协作实现，在进入任何 3D 几何求解之前完成全量类型校验、不变量推导、空间约束一致性检查与胞腔复形定向校验。

### 4.1 类型层级结构

与 `topodraw/typesys.py` 中的 `_SUBTYPE_PARENTS` 完全一致：

```mermaid
classDiagram
    class TopoObj
    class AmbientSpace
    class Assembly
    class CellComplex
    class Cell0
    class Cell1
    class Cell2
    class Cell3
    class CombinatorialGraph
    class Manifold
    class PointSet
    class CurveManifold
    class Surface
    class OrientableSurface
    class NonOrientableSurface
    class Open3Manifold
    class RealizedManifold
    class EmbeddedManifold
    class ImmersedManifold
    class Knot
    class Link
    class Braid
    class Submanifold
    class VertexSet
    class CurveOn
    class SimpleClosedCurve
    class TwoSidedCurve
    class OneSidedCurve
    class EssentialArc
    class Graph
    class SpatialGraph
    class Triangulation
    class PantsDecomposition
    class PlanarDiagram
    class MappingClass

    TopoObj <|-- AmbientSpace
    TopoObj <|-- Assembly
    TopoObj <|-- CellComplex
    TopoObj <|-- Cell0
    TopoObj <|-- Cell1
    TopoObj <|-- Cell2
    TopoObj <|-- Cell3
    TopoObj <|-- CombinatorialGraph
    TopoObj <|-- Manifold
    TopoObj <|-- RealizedManifold
    TopoObj <|-- Submanifold
    TopoObj <|-- PlanarDiagram
    TopoObj <|-- MappingClass

    Manifold <|-- PointSet
    Manifold <|-- CurveManifold
    Manifold <|-- Surface
    Manifold <|-- Open3Manifold
    Surface <|-- OrientableSurface
    Surface <|-- NonOrientableSurface

    RealizedManifold <|-- EmbeddedManifold
    RealizedManifold <|-- ImmersedManifold
    EmbeddedManifold <|-- Knot
    SpatialGraph <|-- Knot
    EmbeddedManifold <|-- Link
    SpatialGraph <|-- Link
    RealizedManifold <|-- Braid
    SpatialGraph <|-- Braid

    Submanifold <|-- VertexSet
    Submanifold <|-- CurveOn
    Submanifold <|-- Graph
    Submanifold <|-- Triangulation
    Submanifold <|-- PantsDecomposition
    CurveOn <|-- SimpleClosedCurve
    CurveOn <|-- EssentialArc
    SimpleClosedCurve <|-- TwoSidedCurve
    SimpleClosedCurve <|-- OneSidedCurve
    Graph <|-- SpatialGraph
```

> **作用域与子类型要点**：
> - `Knot` / `Link` 同时继承自 `EmbeddedManifold` 与 `SpatialGraph`，`Braid` 同时继承自 `RealizedManifold` 与 `SpatialGraph`，因此均支持 `\PlanarDiagram` 与三维渲染。
> - `Assembly` 由 `\begin{construct}[name=X]` 绑定至外层作用域；`CellComplex` 由 `\begin{assemble}[name=K]` 绑定至外层作用域，且内部 0/1/2/3-胞腔仅在 `assemble` 块内可见，外部通过 `\Render(K)` 或 `\Skeleton(K, k)` 引用。

### 4.2 静态类型属性描述符 (Static Trait Descriptor)

每个表达式在静态环境中关联一个 `TypeRecord`：

| 属性字段 | 适用类型 | 值域 | 编译期推导机制 |
| :--- | :--- | :--- | :--- |
| `dim` | `Manifold`, `RealizedManifold`, `Submanifold`, `CellComplex`, `Assembly` | $\{0, 1, 2, 3\}$ | 构造原语赋值；`CellComplex` 取最高非空骨架维数；`Assembly` 为 3 |
| `orientable` | `Surface`, `CellComplex`, `RealizedManifold` | `bool \| None` | 连通和取逻辑与；`\Polygon` 检查同向边对；`\Thickening(G)` 恒为 `True`；`CellComplex` 经 $w_1 = 0$ 二染色校验恒为 `True`（否则报错 `E230`） |
| `closed` | `Surface`, `CellComplex`, `Manifold` | `bool \| None` | `Surface` 等价于 `boundary_count == 0`；`CellComplex` 判定 2-骨架无自由边 |
| `boundary_count` | `Surface`, `CellComplex` | $\mathbb{N}$ | `\Sigma_{g,b} \mapsto b`；`M_1 \# M_2 \mapsto b_1 + b_2`；`CellComplex` 由边界边环分量计数得出 |
| `euler_char` ($\chi$) | `Surface`, `CombinatorialGraph`, `CellComplex` | $\mathbb{Z}$ | $\Sigma_{g,b}$: $2-2g-b$；$N_{k,b}$: $2-k-b$；$\partial N(G)$: $2|V|-2|E|$；`CellComplex`: $\sum_{k=0}^3 (-1)^k f_k$（含曲面块亏格修正 $-2g$ 与多孔/花束边界修正） |
| `ambient` | `RealizedManifold`, `Submanifold`, `Open3Manifold` | `None \| str` | 抽象流形为 `None`；`\Embed`/`\Immerse`/`\TorusKnot`/`\BraidClosure` 为 `"R3"`；子流形指向宿主曲面 |
| `sidedness` | `SimpleClosedCurve` | `"TwoSided" \| "OneSided"` | 可定向曲面恒为 `"TwoSided"`；不可定向曲面按半边翻转链奇偶和 $w_1([\gamma])$ 判定 |

### 4.3 形式化类型推导规则 (Inference Rules)

1. **连通和规则 (`T-ConnSum`)**：
$$\frac{\Gamma \vdash M_1 : \mathrm{Manifold}\langle d \rangle \quad \Gamma \vdash M_2 : \mathrm{Manifold}\langle d \rangle \quad d \in \{1, 2\}}{\Gamma \vdash M_1 \# M_2 : \mathrm{Manifold}\langle d \rangle \;\text{with}\; \chi = \chi_1 + \chi_2 - 2\;(d=2),\; b = b_1 + b_2,\; \text{ori} = \text{ori}_1 \land \text{ori}_2}$$
*(注：一维情况支持单分量纽结连通和 $K_1 \# K_2$，拒绝多分量环链的歧义连通和，报错 `E205`。)*

2. **Dehn Twist 规则 (`T-DehnTwist`)**：
$$\frac{\Gamma \vdash \alpha : \mathrm{TwoSidedCurve}\langle S_1 \rangle \quad \Gamma \vdash \beta : \mathrm{Submanifold}\langle 1, S_2 \rangle \quad S_1 \equiv S_2 \quad k \in \mathbb{Z}}{\Gamma \vdash \mathrm{Dehn}_{\alpha}^{k}(\beta) : \mathrm{type}(\beta)}$$

3. **图增厚与覆叠图规则 (`T-GraphThickening` & `T-CoveringGraph`)**：
$$\frac{\Gamma \vdash G=(V,E) : \mathrm{CombinatorialGraph} \quad \text{connected}(G)}{\Gamma \vdash \mathrm{Thickening}(G) : \mathrm{OrientableSurface}\;\text{with}\; g = |E|-|V|+1,\; \chi = 2|V|-2|E|,\; b=0}$$
$$\frac{\Gamma \vdash G=(V,E) : \mathrm{CombinatorialGraph} \quad n \ge 1 \quad \pi \in S_n\;\text{(bijection)} \quad 1 \le e \le |E|}{\Gamma \vdash \mathrm{CoveringGraph}[\text{sheets}=n, \text{perm}=\pi](G, e) : \mathrm{CombinatorialGraph}\;\text{with}\; |V'|=n|V|,\; |E'|=n|E|}$$
若覆叠图连通，则 $\partial N(\widetilde{G})$ 自动满足 Riemann–Hurwitz 关系 $g(\widetilde{S}) = 1 + n(g(S) - 1)$。

4. **空间约束块一致性规则 (`T-Construct`)**：
对 `\begin{construct}[name=X]` 内所有 `\Inside(A, B)` 边构成的有向包含图 $G_{\text{in}}$ 与 `\Outside(A, B)` 集合 $E_{\text{out}}$：
- **无环性 (`E220`)**：$G_{\text{in}}$ 必须为严格 DAG（不存在 $A \subset \dots \subset A$）；
- **无矛盾性 (`E221`)**：传递闭包 $G_{\text{in}}^+$ 与 $E_{\text{out}}$ 不交（同一对对象不能同时声明在内部与外部）；
- **类型与作用域合规 (`E222`)**：每个谓词操作数满足精确类型签名（例如 `\CoreIn` / `\Thread` / `\MeridianCut` 要求第二参数为 `\mathbb{T}^2`），且空间约束只能出现在 `\begin{construct}` 内。

5. **类 CW 胞腔拼装验证规则 (`T-Assemble`)**：
对 `\begin{assemble}[name=K]` 内全部 0/1/2/3-胞腔，[`analyze_cell_complex()`](../topodraw/cell_analysis.py#L385) 在零三维条件下验证：
- **边界环合法性 (`E231`)**：所有 2-胞腔的边界边序列必须首尾闭合且无零长回溯；块边界元数符合 `TILE_SPECS`；3-胞腔 `\Ball`/`\Solid` 的边界面集必须组成闭合无缺口的 2-维流形壳；
- **严格可定向性 (`E230`)**：将每条内部边视作关联 2-胞腔之间的定向约束，在面邻接图上做 BFS 符号传播校验第一 Stiefel–Whitney 类 $w_1 = 0$，拦截自粘合克莱因瓶、莫比乌斯带、交叉帽及任意定向矛盾循环；
- **三维可实现性与球面校验 (`E232`)**：任意 2-胞腔至多被 2 个 3-胞腔共享；非分支闭合圆盘边界禁止自捏 8 字；`\Ball(...)` 的边界壳必须拓扑同胚于 $\mathbb{S}^2$（$\chi = 2$，若为环面 $\chi=0$ 或高亏格边界则提示改用 `\Solid`）。

### 4.4 编译期静态诊断与报错代码总表

| 错误码 | 名称 | 所在模块 | 触发条件与诊断说明 |
| :--- | :--- | :--- | :--- |
| **`E100`** | `SyntaxError` / `LexError` | `parser.py` | 非法词法字符或文法结构错误 |
| **`E101`** | `ForbiddenBareBackslash` | `parser.py` | 禁止裸 `\`（如 `R^3 \ K`），请使用 `\setminus` |
| **`E102`** | `UnbracedMultiCharScript` | `parser.py` | 多字符上下标未用 `{...}` 包裹（如 `a_10`） |
| **`E103`** | `DoubleSuperscript` | `parser.py` | 带撇号标识符直接接 `^`（如 `\beta'^2`），请写作 `(\beta')^2` |
| **`E104`** | `UnsupportedDehnShorthand` | `typesys.py` | 未绑定 `T` 时写 `T_\alpha(\beta)`，强制使用 `\Dehn_\alpha(\beta)` |
| **`E200`** | `TypeAnnotationMismatch` / `ArityError` / `UnsupportedOperator` 等 | `typesys.py` | 静态类型注解不匹配、参数个数/维数错误、不支持的算子或运算符 |
| **`E201`** | `InvalidDehnTwistAxis` | `typesys.py` | 沿单侧曲线（如莫比乌斯带 `\Core`）或非简单闭曲线做 Dehn 扭转 |
| **`E202`** | `AmbientMismatch` | `typesys.py` | 曲线宿主曲面不匹配或环境空间不一致 |
| **`E203`** | `NonEmbeddableClosedSurface` | `typesys.py` | 闭不可定向曲面（如克莱因瓶、$\mathbb{R}P^2$）调用 `\Embed(\cdot, \mathbb{R}^3)`（Alexander 对偶定理），提示改用 `\Immerse` |
| **`E204`** | `ComplementOfAbstractManifold` | `typesys.py` | 对未实现于 $\mathbb{R}^3$ 的抽象流形求补空间 $\mathbb{R}^3 \setminus M$ |
| **`E205`** | `ConnectedSumDimensionMismatch` / `LinkConnectedSumAmbiguous` | `typesys.py` | 不同维流形连通和，或对多分量环链做歧义连通和 |
| **`E206`** | `IndexOutOfRange` / `IncompatibleBoundaryGluing` / `EmptyBoundary` | `typesys.py` | 环柄、边界或分量编号越界，或粘合边界类型不兼容 |
| **`E207`** | `NonSimpleCutOrSurgery` | `typesys.py` | 沿非简单曲线切割，或沿单侧曲线执行 `\Surgery` |
| **`E208`** | `InvalidPolygonWord` | `typesys.py` | 多边形边出现 $>2$ 次或指数非 $\pm 1$ |
| **`E209`** | `InvalidTriangulationTopology` | `typesys.py` | 环面商格退化（$m < 3$ 或 $n < 3$）或显式面表违反流形性 / $\chi$ |
| **`E210`** | `AbstractGraphPlanarProjection` | `typesys.py` | 对未嵌入空间的抽象图调用 `\PlanarDiagram` |
| **`E211`** | `InvalidBraidWord` / `InvalidBraidClosure` | `typesys.py` | Artin 辫群 $B_n$ 生成元下标超出 $1 \dots n-1$，或非法闭辫输入 |
| **`E212`** | `NonCoprimeTorusKnot` / `InvalidTorusParameters` | `typesys.py` | `\TorusKnot(p, q)` 中 $\gcd(|p|, |q|) > 1$（提示改用 `\TorusLink`） |
| **`E214`** | `InvalidGraphSpec` / `InvalidCoveringSpec` / `InvalidThickening` / `InvalidEdgeLoopHost` | `typesys.py` | 图边端非法、覆叠置换非 $\{1..n\}$ 双射、非连通图增厚或非图曲面提取 `\EdgeLoop` |
| **`E220`** | `CyclicContainment` | `typesys.py` | `\begin{construct}` 中 `\Inside` 关系存在严格循环依赖 |
| **`E221`** | `ContradictorySpatialConstraint` | `typesys.py` | 同一对对象同时处于 `\Inside` 与 `\Outside`（含传递闭包） |
| **`E222`** | `InvalidConstraintOperand` / `ConstraintOutsideConstruct` | `typesys.py` | 空间约束操作数类型不匹配，或在 `\begin{construct}` 之外使用约束谓词 |
| **`E230`** | `NonOrientableAssembly` | `cell_analysis.py` | `\begin{assemble}` 拼装出不可定向曲面/复形（$w_1 \ne 0$，如克莱因瓶或莫比乌斯带） |
| **`E231`** | `InvalidCellBoundary` | `cell_analysis.py`, `typesys.py` | 胞腔边界环未闭合、回溯、参数错误、3-胞腔壳有缺口或在 `assemble` 外/内混用错误语句 |
| **`E232`** | `UnhandleableCellTopology` | `cell_analysis.py` | 非流形 3-胞腔共享（单面被 $>2$ 个 3-胞腔共享）、`\Ball` 边界非球面（$\chi \ne 2$）或非法分枝奇点 |
| **`E301`** | `StyleLeakageInTopology` / `InvalidSemanticRole` | `parser.py`, `typesys.py` | 在 `.tex` 源码中混入 `color`/`stroke`/`camera` 等视觉参数，或使用非法语义 `role` |
| **`E302`** | `StyleSyntaxError` | `parser.py` | `.style` 样式表词法或语法错误 |

---

## 5. 核心标准库原语、约束谓词与胞腔积木清单 (Standard Library Reference)

### 5.1 0D / 1D / 2D 基础空间与流形构造

| 语法原语 | 静态类型 | 拓扑不变量与说明 |
| :--- | :--- | :--- |
| `\mathbb{R}^2`, `\mathbb{R}^3`, `\mathbb{S}^3` | `AmbientSpace` | 欧氏平面、三维空间、三维球面环境空间 |
| `\Point`, `\Points(n)`, `\mathbb{S}^0` | `PointSet` | 单点、$n$ 个离散点、0 维球面 |
| `\mathbb{S}^1`, `\Arc`, `\mathbb{I}`（或 `[0,1]`） | `CurveManifold` | 单位圆周 (`closed=True`)、开/闭弧段 (`closed=False`) |
| `\Sigma_{g,b}`（简写 `\Sigma_g`） | `OrientableSurface` | 亏格 $g \ge 0$、边界数 $b \ge 0$，$\chi = 2 - 2g - b$ |
| `\mathbb{S}^2`, `\mathbb{T}^2`, `\mathbb{D}^2`, `\Disk`, `\Annulus`, `\Pants` | `OrientableSurface` | $\Sigma_{0,0}, \Sigma_{1,0}, \Sigma_{0,1}, \Sigma_{0,2}, \Sigma_{0,3}$ 的规范别名 |
| `N_{k,b}`, `\mathbb{R}P^2`, `\KleinBottle` (`\mathbb{K}`), `\MobiusBand` (`\mathbb{M}`) | `NonOrientableSurface` | $k$ 个交叉帽与 $b$ 个边界的不可定向曲面，$\chi = 2 - k - b$ |
| `M_1 \times M_2` | `Manifold` | 笛卡尔乘积流形（如 $\mathbb{S}^1 \times \mathbb{S}^1 \cong \mathbb{T}^2$） |

### 5.2 基本多边形、裤子图与流形拓扑手术

| 语法原语 | 静态类型 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\Polygon\langle w_1, \dots, w_m \rangle` | `Surface` | 任意定向边词基本多边形粘合；编译期自动推导 $V, E, F, \chi, b$ 与可定向性 |
| `\PantsGraph(P, E)` | `OrientableSurface` | 显式裤子图构造 |
| `M_1 \# M_2`（或 `M_1 \conn M_2`） | `Manifold` / `Knot` | 流形或单分量纽结的连通和 |
| `M_1 \sqcup M_2` | `Manifold` | 不交并 |
| `\partial M`, `\partial_i M` | `Manifold` | 提取完整边界或第 $i$ 边界分量 |
| `\Glue[orientation=reversing\|preserving, twist=k](...)` | `Surface` | 沿指定边界分量粘合 |
| `\Cut(S, \gamma)`, `\CapDisk(S, \partial_i S)`, `\Puncture(S, n)`, `\Surgery(S, \gamma)` | `Surface` | 切割、封盘、打孔与沿双侧曲线的 0-手术 |

### 5.3 曲面曲线、映射类群与内蕴测地拉直

| 语法原语 | 静态类型 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\Meridian(S, i)`, `\Longitude(S, i)`, `\Waist(S, i)`, `\Cuff(S, i)`, `\Bridge(S, i, j)`, `\Equator(S)` | `TwoSidedCurve` | 曲面第 $i$ 把手经纬线、分离腰线、边界袖口、跨把手桥曲线与赤道 |
| `\Core(M)` | `OneSidedCurve` / `TwoSidedCurve` | `\MobiusBand`（单侧）或 `\Annulus`（双侧）的核心圆周 |
| `\Curve(M, p, q)` 或 `\Curve(M, (p, q))` | `TwoSidedCurve` / `CurveOn` | 嵌入环面 $M$ 上的 $(p,q)$ 同调曲线（$\gcd(|p|,|q|)=1$ 时为简单双侧闭曲线） |
| `\Dehn[convention=right\|left]_{\alpha}^{k}(\beta)` | `type(\beta)` / `MappingClass` | 沿双侧曲线 $\alpha$ 的 $k$ 次 Dehn 扭转（支持多幂次复合与抵消，如 $T_{\alpha_1}^{-1} T_{\alpha_1}^{3}(\beta_1) = T_{\alpha_1}^{2}(\beta_1)$） |
| `\Geodesic(\gamma)`, `\Relax[flow=geodesic\|curve_shortening](\gamma)` | `type(\gamma)` | 内蕴测地拉直 / 曲线缩短流标记 |

### 5.4 三角剖分与曲面图

| 语法原语 | 静态类型 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\LatticeTriangulate[m=M, n=N, shear=s, diag=pos\|neg](M)` | `Triangulation` | 平直环面 $\mathbb{R}^2 / \Lambda$ 上的 $M \times N$ 六正则商格三角剖分（要求 $M \ge 3, N \ge 3$） |
| `\Triangulate[subdiv=k](S)`, `\GeodesicMesh(\mathcal{T})`, `\Relax[flow=geodesic](\mathcal{T})` | `Triangulation` | 通用曲面三角剖分与测地边松弛 |
| `\DualGraph(\mathcal{T})`, `\SurfaceGraph(S, V, E)` | `Graph` | 对偶图与曲面嵌入式 1-维图 |
| `\Vertices(X)`, `\Edges(X)`, `\Faces(X)` | `VertexSet` / `Submanifold` | 抽取剖分或图的 0/1/2-维骨架 |

### 5.5 通用图增厚曲面与覆叠图引擎（v2.0 新增）

| 语法原语 | 静态类型 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\Graph\langle (u_1, v_1), \dots, (u_m, v_m) \rangle` | `CombinatorialGraph` | 定义任意有限多重图 $G=(V,E)$（支持平行边与自环 $(v, v)$，如 $K_4$、$Q_3$、3-瓣花束） |
| `\CoveringGraph[sheets=n, perm={p_1,\dots,p_n}](G, e)` | `CombinatorialGraph` | 按指定分支边 $e$ 与单值置换 $\pi \in S_n$（省略 `perm` 默认 $n$-循环置换 $(1\;2\;\cdots\;n)$）构造 $n$-叶覆叠图（含非循环/不规则 Schreier 覆叠图） |
| `\Thickening(G)` | `OrientableSurface` | 对连通多重图 $G$ 取光滑三维增厚边界 $\partial N(G) \cong \Sigma_g$，精确满足 $g = |E| - |V| + 1, \chi = 2|V| - 2|E|$ |
| `\EdgeLoop[cut](S)` 或 `\EdgeLoop(S, i)` | `TwoSidedCurve` | 提取图增厚曲面 $S = \partial N(G)$ 上围绕指定边（或 `[cut]` 自动选定全部覆叠提升分支边）的精确法平面经圈 |

### 5.6 零目录 1D 纽结、环链与 Artin 辫群（v2.0 重构）

| 语法原语 | 静态类型 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\TorusKnot(p, q)` | `Knot` | 任意互素 $(p, q)$ 环面纽结（静态验证 $\gcd(|p|,|q|)=1$，否则触发 `E212`） |
| `\TorusLink(p, q)` | `Link` | 任意 $(p, q)$ 环面环链，分量数为 $c = \gcd(|p|,|q|)$ |
| `\Braid[strands=n]\langle \sigma_{i_1}^{\pm 1}, \dots \rangle` | `Braid` | 任意 $n$-股 Artin 辫群 $B_n$ 元素（静态验证 $1 \le i_k \le n-1$，自动求置换、闭辫分量数与 writhe） |
| `\BraidClosure(\beta)` | `Knot` / `Link` | 对任意 Artin 辫 $\beta \in B_n$ 执行**通用三维 Alexander 闭辫**与弹性绳长松弛（按循环数自动归类为 `Knot` 或 `Link`） |
| `\Mirror(K)` | `type(K)` | 任意纽结、环链或辫的镜像反射 |
| `K_1 \# K_2` | `Knot` | 任意两个单分量纽结的三维连通和 |

### 5.7 三维实现、自交提取与平面图

| 语法原语 | 静态类型 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\Embed[layout=standard\|linear\|symmetric](M, \mathbb{R}^3)` | `EmbeddedManifold` | 可定向曲面或带边不可定向曲面的标准 $\mathbb{R}^3$ 光滑嵌入 |
| `\Immerse[model=...](M, \mathbb{R}^3)` | `ImmersedManifold` | 不可定向闭曲面的一般位置沉浸（克莱因瓶：`figure_8` / `bottle` / `lawson`；$\mathbb{R}P^2$：`boys_surface` / `cross_cap` / `roman_surface`） |
| `\SelfInt(M_{\text{imm}})` | `SpatialGraph` | 机械 Möller 三角形-三角形自交提取（双点曲线与三重点） |
| `\mathbb{R}^3 \setminus X` | `Open3Manifold` | 已实现三维流形或空间图的补空间 |
| `\PlanarDiagram(G)` | `PlanarDiagram` | 将 `SpatialGraph` / `Knot` / `Link` / `Braid` 投影为带上下交叉信息的平面图 |

### 5.8 声明式空间-拓扑约束块（`\begin{construct}`，v2.0 新增）

在 `\begin{construct}[name=X] ... \end{construct}` 中，先用绑定声明任意数量的通用原语（`\mathbb{S}^2`、`\mathbb{T}^2`、`\Disk`/`\mathbb{D}^2`、`\mathbb{S}^1`、`\Arc`/`\mathbb{I}`、`\Point`），再声明任意组合的 11 个通用空间-拓扑约束谓词，以及可选的 `\Render` / `\Annotate`：

| 约束谓词 | 合法操作数签名 | 几何与拓扑语义 |
| :--- | :--- | :--- |
| `\Inside(X, S)` | `(任意成员, 闭曲面 S)` | 声明 $X$ 严格位于闭曲面 $S$ 所围有界区域内部（参与 `E220` 无环检测与 `E221` 矛盾检测） |
| `\Outside(X, S_1, \dots)` | `(任意成员, 闭曲面列表)` | 声明 $X$ 位于障碍闭曲面 $S_1, \dots$ 的外部（若 $X$ 为 `\Arc` 则触发三维避障路径绕行） |
| `\Disjoint(X_1, X_2, \dots)` | `(至少 2 个成员)` | 声明各对象互不相交（在连续求解器中施加排斥间隔势能） |
| `\Tangent(S_1, S_2[, p])` 或 `\Tangent(S, p)` | `(曲面, 曲面[, 点])` 或 `(曲面, 点)` | 声明两曲面外切或内切（可选显式切点 `p`）；当 $\ge 3$ 个互在外部的球面共享同一切点 `p` 时，后端自动切换为光滑捏尖气球曲面（pinched balloon）避免虚假重叠 |
| `\On(x, S)` | `(点或曲线, 曲面)` | 声明点或曲线附着于曲面 $S$ 表面 |
| `\Pin(c, p)` | `(圆周或弧, 点)` | 将闭圆周 `\mathbb{S}^1` 或开弧 `\Arc` 固定经过基点 `p`（用于楔和花束环） |
| `\Connect(a, A, B)` | `(开弧 a, 端点 A, 端点 B)` | 用 1-胞腔弧 `a` 连接两个顶点或曲面（配合 `\Outside` 自动绕过全部障碍球体） |
| `\CoreIn(c, T)` | `(圆周 c, 环面 T)` | 声明闭圆周 `c` 为实心环面 `T` 的内部核心轴环 |
| `\Thread(c, T)` | `(圆周 c, 环面 T)` | 声明闭圆周 `c` 穿过环面 `T` 的中心孔洞并与核心环形成 Hopf 链结（$|\mathrm{lk}| = 1$） |
| `\Link(c_1, c_2)` | `(圆周 c_1, 圆周 c_2)` | 声明两条圆周在 $\mathbb{R}^3$ 中形成非平凡链结（求解后经离散 Gauss 环绕数验证 $|\mathrm{lk}| = 1$） |
| `\MeridianCut(D, T)` | `(圆盘 D, 环面 T)` | 将经圆盘 `D` 作为环面 `T` 的横截子午截盘均匀分布插入环管内部 |

### 5.9 类 CW 胞腔积木拼装（`\begin{assemble}`，v2.0 新增）

在 `\begin{assemble}[name=K] ... \end{assemble}` 中，按 0/1/2/3-骨架显式声明胞腔并通过共享边界（支持逆向引用 `e^{-1}`、`c^{-1}`、`B^{-1}`）进行乐高式粘合：

| 骨架层级 | 积木原语与别名 | 参数签名与拓扑类型 | 几何与粘合说明 |
| :---: | :--- | :--- | :--- |
| **0-骨架** | `\Vertex`（别名 `\Point`） | 无参 $\to$ `Cell0` | 显式 0-胞腔顶点（纯圆周/花束拼装可完全省略冗余顶点） |
| **1-骨架** | `\Edge(u, v)` / `\Arc(u, v)` | `(Cell0, Cell0)` $\to$ `Cell1` | 直线棱边 / 弯曲弧边 |
| **1-骨架** | `\Loop(v)` | `(Cell0)` $\to$ `Cell1` | 基于顶点 $v$ 的闭自环 |
| **1-骨架** | `\mathbb{S}^1` | 常量 $\to$ `Cell1` | 免顶点的自由闭圆周缝合口（用于曲面模块无缝对接） |
| **1-骨架** | `B \coloneqq \mathbb{S}^1 \vee \dots \vee \mathbb{S}^1` 或 `a \vee b` | 花束并 $\to$ `Cell1` | 免冗余顶点的 $k$-瓣一维花束边界（$k \ge 2$，无交叉极坐标梅花叶几何） |
| **2-骨架（平面）** | `\Tri(e_1, e_2, e_3)` | 3 边闭环 $\to$ `Cell2` (`disk`) | 平面三角形 2-胞腔 |
| **2-骨架（平面）** | `\Quad(e_1, \dots, e_4)` | 4 边闭环 $\to$ `Cell2` (`disk`) | 平面四边形 2-胞腔（也支持自粘合如 `\Quad(a,b,a^{-1},b^{-1}) \cong \mathbb{T}^2$） |
| **2-骨架（平面）** | `\Face(...)`, `\FlatDisk(...)`（别名 `\Disk`） | 任意闭合 1-环 $\to$ `Cell2` (`disk`) | 平面多边形面 / 平面圆盘封口或内部隔盘 |
| **2-骨架（平面）** | `\Annulus(c_1, c_2)` | 2 个边界环 $\to$ `Cell2` (`annulus`) | 平面环形法兰/环带 |
| **2-骨架（平面）** | `\Plate(c_0, c_1, \dots, c_m)` | $n \ge 2$ 个边界环 $\to$ `Cell2` (`surface_nb`) | 平面多孔圆盘（外圈 $c_0$ + 内孔 $c_1, \dots, c_m$，自由拼装高亏格平台） |
| **2-骨架（曲面）** | `\Dome(c)` / `\Dome(e_1, \dots)` | 1 个边界环 $\to$ `Cell2` (`disk`) | 光滑凸穹顶盖面 |
| **2-骨架（曲面）** | `\Cone([v,] c)` | `[顶点,] 1 边界环` $\to$ `Cell2` (`cone`) | 圆锥面（省略顶点 $v$ 自动生成隐式锥尖） |
| **2-骨架（曲面）** | `\Strip(e_1, \dots, e_4)` | 4 边闭环 $\to$ `Cell2` (`disk`) | 光滑 Coons 双线性曲面条带 |
| **2-骨架（曲面）** | `\Saddle(e_1, \dots, e_k)` | $\ge 4$ 边闭环 $\to$ `Cell2` (`disk`) | 双曲马鞍/猴鞍曲面片（$k=6$ 为经典猴鞍） |
| **2-骨架（曲面）** | `\Tube(c_1, c_2)`（别名 `\Cylinder`） | 2 个边界环 $\to$ `Cell2` (`annulus`) | 光滑曲面直管/弯管（支持自粘合 `\Tube(c, c^{-1}) \cong \mathbb{T}^2$） |
| **2-骨架（曲面）** | `\Arch(c_1, c_2)` | 2 个边界环 $\to$ `Cell2` (`annulus`) | 拱形把手桥管（用于附着环柄与跨孔桥接） |
| **2-骨架（曲面）** | `\Pants(c_1, c_2, c_3)` | 3 个边界环 $\to$ `Cell2` (`pants`) | 三通裤子曲面构件（$\Sigma_{0,3}$） |
| **2-骨架（曲面）** | `\WedgeCap(B)`（别名 `\WedgeDome`） | $k$-瓣花束 $B$ $\to$ `Cell2` (`wedge_disk`) | 边界为 $\bigvee_{i=1}^k \mathbb{S}^1$ 的曲面帽块 |
| **2-骨架（曲面）** | `\Homotopy(c_1, c_2)`（别名 `\PinchTube`） | 2 个边界（圆周或花束）$\to$ `Cell2` (`homotopy`) | 同伦配边收缩管（如 $\mathbb{S}^1 \vee \mathbb{S}^1 \rightsquigarrow \mathbb{S}^1$、3-瓣花束配边或花束到花束配边） |
| **2-骨架（曲面）** | `\Hub[genus=g](c_1, \dots, c_n)`（别名 `\Patch`） | $n \ge 1$ 个边界环，可选 `genus=g` $\to$ `Cell2` (`surface_nb`) | 任意 $n$-边界、任意亏格 $g \ge 0$ 的曲面中心枢纽块 $\Sigma_{g,n}$（经 SDF 生成） |
| **3-骨架** | `\Ball(f_1, \dots, f_m)` | 闭合 2-胞腔集 $\to$ `Cell3` | 实心三维球胞腔（编译期强制验证边界 $\chi = 2$，否则报错 `E232`） |
| **3-骨架** | `\Solid(f_1, \dots, f_m)` | 闭合 2-胞腔集 $\to$ `Cell3` | 任意闭可定向曲面所围实心三维室（如实心环面 $\chi = 0$） |
| **骨架切片** | `\Skeleton(K, k)` | `(CellComplex, k \in \{0,1,2,3\})` $\to$ `CellComplex` | 在 `panel` 中抽取胞腔复形 $K$ 的 $k$-维骨架 $K^{(k)}$ 用于分步教学展示 |

### 5.10 视图与语义角色指令 (`VIEW_MACRO`)

| 指令 | 语义参数（零视觉数值） | 说明 |
| :--- | :--- | :--- |
| `\Render[role=..., tag=...](x_1, \dots)` | `role`: `primary \| context \| emphasis \| auxiliary \| shell`<br>`tag`: 任意语义标签 | 声明参与渲染的对象及其语义层级 |
| `\Annotate[pos=auto, component=i](x, \text{...})` | `pos`: `auto \| along \| vertex`; `component`: 1-indexed 分量 | 绑定 LaTeX 数学标注，自动执行无遮挡避让布局 |
| `\Focus(x)` | — | 提升对象 `x` 在几何自动相机打分函数中的权重 |
| `\Arrow(A, B[, \text{...}])` | — | 在多面板 `topofigure` 中自动连接包含 `A` 与 `B` 的面板并标注映射箭头 |
| `\Export(...)` | — | 可选导出声明指令 |

---

## 6. AST $\to$ Zero-3D Topological IR (TIR v2.0) 降级规范

TIR v2.0（定义于 [`topodraw/ir.py`](../topodraw/ir.py)）是前端与六大几何引擎之间的唯一 JSON 契约。**全量数据结构严禁包含任何三维坐标 $(x,y,z)$、像素尺寸或 RGB 颜色。**

### 6.1 核心 IR 数据结构 Schema（TIR v2.0）

```typescript
// ============================================================================
// TopoDraw Topological IR (TIR v2.0) — Canonical Schema (Zero 3D Coordinates)
// ============================================================================

type EntityId = string; // Deterministic SSA id: surf_001, graph_001, asm_001, cell_001, ...

interface IRProgram {
  ir_version: "2.0";
  entities: Record<EntityId, IREntity>;
  figures: IRFigure[];
}

type IREntity =
  | IRCombinatorialGraph
  | IRSurface
  | IRCurveOnSurface
  | IRTriangulation
  | IRSubSkeleton
  | IRRealization
  | IRComplement3D
  | IRSpatialGraph
  | IRCurveManifold
  | IRBraid
  | IRKnotLink
  | IRPlanarDiagram
  | IRConstraintAssembly
  | IRCellComplex
  | IRSkeletonView;

// 1. General Finite Multigraph & Graph-to-Surface Handlebody Spec
interface HandleGraphSpec {
  num_vertices: number;
  edges: Array<[number, number]>;       // 0-indexed (u, v); u == v is self-loop
  cut_edges: number[];                  // 0-indexed edge indices for \EdgeLoop[cut]
  components: number;
  betti_1: number;                      // |E| - |V| + components
  euler_char: number;                   // |V| - |E|
  covering_sheets?: number | null;
  sheet_of_vertex?: number[] | null;
}

interface IRCombinatorialGraph {
  kind: "CombinatorialGraph";
  id: EntityId;
  graph: HandleGraphSpec;
}

// 2. Abstract 2-Manifold (4 Combinatorial Representations)
interface IRSurface {
  kind: "Surface";
  id: EntityId;
  invariants: {
    dim: number;
    orientable: boolean;
    genus_or_crosscaps: number;
    boundary_count: number;
    euler_char: number;
  };
  repr_format: "PantsDecompositionGraph" | "SignHalfEdgeMesh" | "LatticeQuotient" | "HandleGraph";
  repr_data: PantsDecompositionGraph | SignHalfEdgeMesh | LatticeQuotient | HandleGraphSpec;
  components: number;
}

// 3. Curves, Triangulations, Realizations & 1D Knots/Links/Braids
interface IRCurveOnSurface {
  kind: "CurveOnSurface";
  id: EntityId;
  host_surface: EntityId;
  simple: boolean;
  closed: boolean;
  sidedness: "TwoSided" | "OneSided";
  dehn_thurston: Array<{ seam_or_cuff_id: number; intersection_m: number; twist_t: number }>;
  relax_flow: "none" | "geodesic" | "curve_shortening";
  slope?: [number, number] | null;
  curve_kind: "canonical" | "meridian" | "longitude" | "waist" | "cuff" | "core" | "bridge" | "equator" | "edge_loop";
  edge_indices: number[];               // Used when curve_kind == "edge_loop"
}

interface IRKnotLink {
  kind: "KnotLink";
  id: EntityId;
  family: "torus_knot" | "torus_link" | "braid_closure" | "composite_knot";
  name: string;
  components: number;
  crossing_number: number;
  chirality: number;
  mirror: boolean;
  torus_pq?: [number, number] | null;
  summands: Array<Record<string, unknown>>;
  braid_strands?: number | null;
  braid_word: Array<{ generator: number; sign: 1 | -1 }>;
  linking_matrix: number[][];
  pd_crossings: Array<{ crossing_id: number; arcs: [number, number, number, number]; sign: 1 | -1 }>;
  invariants: Record<string, unknown>;
  ambient: "R3";
}

// 4. Declarative Spatial-Topological Constraint Assembly (\begin{construct})
interface IRConstraintAssembly {
  kind: "ConstraintAssembly";
  id: EntityId;
  name?: string | null;
  members: Array<{
    member_id: string;
    symbol: string;
    prim_kind: "sphere" | "torus" | "surface" | "disk" | "circle" | "arc" | "point";
    params: Record<string, unknown>;
    role?: string | null;
    tags: string[];
    label_latex?: string | null;
  }>;
  constraints: Array<{
    kind: "inside" | "outside" | "disjoint" | "tangent" | "on" | "pin" | "connect" | "core_in" | "thread" | "link" | "meridian_cut";
    args: string[];                     // member_ids
    options: Record<string, unknown>;
  }>;
}

// 5. CW-Like Cellular Building-Block Complex (\begin{assemble})
interface IRCellComplex {
  kind: "CellComplex";
  id: EntityId;
  name?: string | null;
  vertices: Array<{ cell_id: string; symbol: string; implicit: boolean; role?: string | null; tags: string[]; label_latex?: string | null }>;
  edges: Array<{ cell_id: string; symbol: string; edge_kind: "edge" | "arc" | "loop" | "circle"; src?: string | null; dst?: string | null; role?: string | null; tags: string[]; label_latex?: string | null }>;
  faces: Array<{
    cell_id: string;
    symbol: string;
    tile_kind: "tri" | "quad" | "face" | "flat_disk" | "annulus" | "dome" | "cone" | "strip" | "saddle" | "tube" | "arch" | "pants" | "wedge_cap" | "homotopy" | "hub" | "plate";
    is_curved: boolean;
    topology: "disk" | "wedge_disk" | "cone" | "annulus" | "homotopy" | "pants" | "surface_nb";
    boundaries: Array<Array<[string, 1 | -1]>>; // list of oriented edge cycles
    apex?: string | null;
    genus: number;
    orientation_sign: 1 | -1;
    is_interior: boolean;
    is_self_glued: boolean;
    role?: string | null;
    tags: string[];
    label_latex?: string | null;
  }>;
  solids: Array<{ cell_id: string; symbol: string; solid_kind: "ball" | "solid"; boundary_faces: string[]; boundary_chi: number; boundary_genus: number; role?: string | null; tags: string[]; label_latex?: string | null }>;
  invariants: {
    dim: number;
    orientable: boolean;
    closed: boolean;
    f_vector: [number, number, number, number];
    euler_char: number;
    components: number;
    boundary_components: number;
  };
}

interface IRSkeletonView {
  kind: "SkeletonView";
  id: EntityId;
  source_complex: EntityId;
  max_dim: 0 | 1 | 2 | 3;
}

// 6. Figure, Panels & Inter-Panel Arrows
interface IRFigure {
  layout: string;
  style_preset: string;
  style_override_path?: string | null;
  panels: Array<{
    title_latex?: string | null;
    caption_latex?: string | null;
    style_preset?: string | null;
    focus_entities: EntityId[];
    items: Array<{
      entity: EntityId;
      role: "primary" | "context" | "emphasis" | "auxiliary" | "shell";
      tags: string[];
      label_latex?: string | null;
      component_labels: Record<number, string>;
    }>;
  }>;
  arrows: Array<{ src_panel: number; dst_panel: number; label_latex?: string | null }>;
  show_frames: boolean;
}
```

### 6.2 关键算子降级算法规范

1. **可定向曲面与连通和 $\to$ `PantsDecompositionGraph`**：当 $\chi = 2 - 2g - b < 0$ 时，构造 $2g - 2 + b$ 个裤子单元，先建立生成树缝合边保证连通，再依次分配 $b$ 个开边界与 $g$ 个环柄缝合边。
2. **Dehn 扭转 $\to$ $O(1)$ 代数更新**：沿袖口轴 $\alpha$ 施加 $k$ 次 Dehn 扭转直接更新 `DehnThurstonCoord`：$t_i' = t_i + k \cdot m_i$；多次连续扭转（如 $T_{\alpha_1}^{-1}(T_{\alpha_1}^{3}(\beta_1))$）在 IR 阶段直接代数合并为净扭转 $t' = +2$。
3. **基本多边形 $\to$ `SignHalfEdgeMesh`**：单面 $m$-半边按边标号配对，同号配对设 `orientation_flip = true`，并查集计算 $V, E, \chi, b$ 与可定向性。
4. **有限多重图与覆叠图 $\to$ `HandleGraphSpec`**：`\CoveringGraph[sheets=n, perm=...](G, e)` 为每张叶复制 $|V|$ 个顶点，非分支边保持同叶连接，分支边 $e$ 按双射置换 $\pi$ 跨叶连接并全部记入 `cut_edges`，供 `\EdgeLoop[cut]` 自动提取所有提升经圈。
5. **声明式构造块 $\to$ `IRConstraintAssembly`**：保留全部成员原语的抽象类型、内部 `\Render` / `\Annotate` 角色标注以及 11 类无坐标约束关系边，零几何预设。
6. **胞腔拼装块 $\to$ `IRCellComplex`**：写入经过 `analyze_cell_complex()` 校验并统一外定向后的 0/1/2/3-骨架、`boundaries` 定向边环、内部隔面标记 `is_interior`、自粘合标记 `is_self_glued` 与完整 $f$-向量及欧拉示性数 $\chi$。

---

## 7. 样式系统规范 (Style System)

### 7.1 三大全局内置预设与完全样式解耦

TopoDraw v2.0 在 [`topodraw/styles/`](../topodraw/styles) 内置三套覆盖全部拓扑家族（曲面、浸入、图增厚曲面、纽结/环链/辫子、空间约束装配、类 CW 胞腔与三维胞腔室）的全局样式预设，**全部 12 个基准案例的 `.tex` 源码均无需绑定任何外部 `.style` 文件**，可在三种风格之间零修改自由切换：

| 预设名 | 继承关系 | 定位与视觉特性 |
| :--- | :--- | :--- |
| **`modern_shaded`**（全局默认） | 根预设 | 统一不透明缎面浅蓝 Phong/AO 体积着色 + 柔润深海军蓝外轮廓 + 蓝/红/绿多分量一致配色；透明外球壳（`role=shell` / `tag=outer_shell`）与三维胞腔透视外壳（`tag=solid_shell`）采用浅玻璃透视，内部隔面（`tag=cell_interior`）保持半透明可辨 |
| **`immersion_xray`** | `@preset immersion_xray extends modern_shaded` | 半透明磨砂玻璃壳体 + 菲涅尔边缘增厚 + 内部自交线/脊图/背面轮廓虚线全透视 |
| **`hatcher_bw`** | 根预设 | 100% 纯矢量黑白出版线稿（`Surface.Shading { model: flat; }`，跳过全部光栅着色）+ 正交投影 + 隐藏虚线 + 3D 交叉白边断口 |

### 7.2 核心选择器、语义属性与伪状态

| 选择器 / 过滤 / 伪状态 | 典型属性 | 作用说明 |
| :--- | :--- | :--- |
| `Canvas`, `Camera` | `background`, `padding`, `projection`, `elevation_bias`, `avoid_tangency_weight`, `min_crossing_angle` | 画布背景与相机投影偏置 |
| `Surface.Shading` | `model` (`flat`\|`smooth_phong`), `base_color`, `highlight_color`, `shadow_color`, `specular_intensity`, `specular_exponent`, `ambient_occlusion`, `rim_darkening`, `light_dir`, `opacity`, `occlusion` (`opaque`\|`transparent`) | 控制立体着色、透明外球壳（`[role=shell]`、`[tag=outer_shell]`）、三维胞腔壳（`[tag=solid_shell]`）、内部隔面（`[tag=cell_interior]`）、经圆盘（`[tag=meridian_disk]`）及多分量纽结圆管（`[tag=knot_tube]` / `comp_2` / `comp_3`） |
| `Silhouette`, `Boundary`, `Surface.Guide` | `stroke`, `stroke_width`, `dash_array`, `opacity`, `visibility`, `gap_width` | 亚三角形平滑轮廓、开放边界袖口与浸入曲率引导线 |
| `SelfIntersection`, `Submanifold.Curve`, `Submanifold.Edge`, `SpatialGraph.Edge` | `stroke`, `stroke_width`, `dash_array`, `visibility`, `clip_to_silhouette`, `gap_width`, `gap_color` | 自交双点线、曲面曲线、测地剖分边、空间图边、覆叠提升经圈（`[tag=cover_lift]`）与楔和环（`[tag=wedge_loop]`） |
| `PlanarDiagram.Strand` | `stroke`, `stroke_width`, `gap_width`, `gap_color`, `routing` | 2D 平面图与 Artin 辫股线 |
| `Submanifold.Vertex`, `SpatialGraph.Vertex`, `Label` | `shape`, `radius`, `fill`, `halo_color`, `halo_width`, `z_layer`, `silhouette_clamp`, `font_size`, `color` | 前景顶点、三重交点与 LaTeX 数学标注 |
| 伪状态 `:visible` / `:hidden` / `:under` | *(由 HLR 引擎自动注入)* | 区分正面实线、背面虚线/隐藏与交叉点白边断口 |

---

## 8. v2.0 基准用例集 (12 Generalizable Benchmark Cases)

### 8.1 全部 12 个基准案例总览

| 编号 | 文件路径 | 核心引擎与验证重点 |
| :---: | :--- | :--- |
| **Case 1** | [`examples/case1_surface_mcg.tex`](../examples/case1_surface_mcg.tex) | 裤子分解 $\Sigma_{2,1}$、连通和 $\mathbb{T}^2 \# \mathbb{T}^2 \# \mathbb{T}^2$、高次与逆向 Dehn 扭转代数抵消及测地松弛 |
| **Case 2** | [`examples/case2_torus_geodesic_lattices.tex`](../examples/case2_torus_geodesic_lattices.tex) | $SL(2,\mathbb{Z})$ 剪切平直环面六正则商格三角剖分（$3\times 6\;(s=1)$、$4\times 8\;(s=2)$、$3\times 5\;(s=-1, \text{neg})$）与全 0/1/2-骨架抽取 |
| **Case 3** | [`examples/case3_immersions_and_polygons.tex`](../examples/case3_immersions_and_polygons.tex) | 任意基本多边形粘合词（$N_{3,0}$、$\Sigma_2$）、Figure-8 克莱因瓶与 Boy 曲面沉浸、通用 Möller 自交提取与三重点 |
| **Case 4** | [`examples/case4_torus_knots_and_braids.tex`](../examples/case4_torus_knots_and_braids.tex) | 零目录 1D 拓扑：环面曲线 $T(3,4)$、开放 Artin 辫 $\beta_1 \in B_3$、通用 3D 闭辫 $\widehat{(\sigma_1 \sigma_2^{-1})^3}$ 与连通和 $T(2,3)\#\overline{T(2,3)}$ |
| **Case 5** | [`examples/case5_graph_surfaces_and_covers.tex`](../examples/case5_graph_surfaces_and_covers.tex) | 通用图增厚曲面：四面体 $\partial N(K_4)\cong\Sigma_3$、5-叶循环覆叠图 $\partial N(\widetilde{G}_5)\cong\Sigma_{11}$ + 提升切圈、立方体 $\partial N(Q_3)\cong\Sigma_5$ |
| **Case 6** | [`examples/case6_spatial_construct_retracts.tex`](../examples/case6_spatial_construct_retracts.tex) | 声明式 `\begin{construct}` 重构非环链补空间形变收缩（$\mathbb{S}^1\vee\mathbb{S}^1\vee\mathbb{S}^2\vee\mathbb{S}^2$）与 Hopf 链补空间形变收缩（$\mathbb{S}^2\vee\mathbb{T}^2$） |
| **Case 7** | [`examples/case7_cw_homotopy_constructs.tex`](../examples/case7_cw_homotopy_constructs.tex) | 声明式 `\begin{construct}` + `\Arrow` 重构 CW 同伦等价序列 $X \to Y \leftarrow Z \to W$（经圆盘截切、4-球相切环、4-球相切链+避障弧、4-球单点楔和捏尖气球） |
| **Case 8** | [`examples/case8_unseen_generalization_scenes.tex`](../examples/case8_unseen_generalization_scenes.tex) | **零改编译器泛化证明**：3 个全新未见 3D 约束构型（球内居中环面+对偶穿环、$K_4$ 两两外切四面体球+避障桥弧、3-分量非环链花束） |
| **Case 9** | [`examples/case9_cellular_building_blocks.tex`](../examples/case9_cellular_building_blocks.tex) | 类 CW `\begin{assemble}` 积木：共享内隔面的双四面体 3-球 $B_1 \cup_{f_0} B_2$、5 平面方墙+曲面穹顶、6-弧猴鞍片、法兰帽（环带+管+穹顶） |
| **Case 10** | [`examples/case10_curved_and_3d_assemblies.tex`](../examples/case10_curved_and_3d_assemblies.tex) | 纯曲面缝合拼装：3-管环面、裤子+拱柄+穹顶环面、双裤子 $\Sigma_2$ 与穹顶+圆锥+内隔盘双室 3-复形 |
| **Case 11** | [`examples/case11_wedge_homotopy_and_nboundary_tiles.tex`](../examples/case11_wedge_homotopy_and_nboundary_tiles.tex) | 扩展积木库：免顶点花束帽 `\WedgeCap`、2/3-瓣同伦配边 `\Homotopy`、平面多孔板 `\Plate` + `\Arch`、任意 $n$-边界曲面枢纽 `\Hub`（$\Sigma_{0,5}$、$\Sigma_{1,3}$） |
| **Case 12** | [`examples/case12_grand_modular_assemblies.tex`](../examples/case12_grand_modular_assemblies.tex) | 大型模块化拼装：9 块四重对称亏格 5 教堂 $\Sigma_5$（$\chi=-8$）、12 块异构同伦珊瑚（$\chi=-9$）与跨 8 类积木的 9 块平面-曲面混合城堡（$\chi=-1$） |

### 8.2 代表性语法示例

#### 示例 A：通用图增厚曲面与 5-叶循环覆叠（Case 5 节选）

```latex
\begin{topodraw}
  G_{\text{tet}} &\coloneqq \Graph\langle (1,2), (1,3), (1,4), (2,3), (2,4), (3,4) \rangle \\
  S_{\text{tet}} : \Surface &\coloneqq \Thickening(G_{\text{tet}}) \\
  G_3 &\coloneqq \Graph\langle (1,1), (1,1), (1,1) \rangle \\
  \widetilde{G}_5 &\coloneqq \CoveringGraph[sheets=5](G_3, 3) \\
  \widetilde{S}_{11} : \Surface &\coloneqq \Thickening(\widetilde{G}_5) \\
  C_{\text{cut}} &\coloneqq \EdgeLoop[cut](\widetilde{S}_{11})
\end{topodraw}
```
编译期自动推导 $S_{\text{tet}}$ 为 $g = 6 - 4 + 1 = 3, \chi = -4$，并按 Riemann–Hurwitz 推导 $\widetilde{S}_{11}$ 为 $g = 1 + 5(3 - 1) = 11, \chi = -20$。

#### 示例 B：声明式空间-拓扑约束装配（Case 6 节选）

```latex
\begin{construct}[name={R_{\text{lk}}}]
  S &\coloneqq \mathbb{S}^2 \\
  T &\coloneqq \mathbb{T}^2 \\
  A, B &\coloneqq \mathbb{S}^1 \\
  x_0 &\coloneqq \Point \\
  &\Inside(T, S) \\
  &\Tangent(T, S, x_0) \\
  &\CoreIn(A, T) \\
  &\Inside(B, S) \\
  &\Outside(B, T) \\
  &\Thread(B, T) \\
  &\Render[role=emphasis](A, B) \\
  &\Annotate(A, \text{$A$}) \\
  &\Annotate(B, \text{$B$}) \\
  &\Annotate(x_0, \text{$x_0$})
\end{construct}
```
零三维坐标、零模板名；仅删去 `\Tangent(T, S, x_0)` 即自动泛化为 Case 8 的居中实心环面构型。

#### 示例 C：类 CW 胞腔积木拼装（Case 12 节选：亏格 5 闭曲面教堂 $\Sigma_5$）

```latex
\begin{assemble}[name={K_{\text{cath}}}]
  c_1, c_2, c_3, c_4 &\coloneqq \mathbb{S}^1 \\
  a_1, b_1, a_2, b_2, a_3, b_3, a_4, b_4 &\coloneqq \mathbb{S}^1 \\
  H_0 &\coloneqq \Hub[genus=1](c_1, c_2, c_3, c_4) \\
  P_1 &\coloneqq \Pants(c_1^{-1}, a_1, b_1) \\
  P_2 &\coloneqq \Pants(c_2^{-1}, a_2, b_2) \\
  P_3 &\coloneqq \Pants(c_3^{-1}, a_3, b_3) \\
  P_4 &\coloneqq \Pants(c_4^{-1}, a_4, b_4) \\
  A_1 &\coloneqq \Arch(b_1^{-1}, a_2^{-1}) \\
  A_2 &\coloneqq \Arch(b_2^{-1}, a_3^{-1}) \\
  A_3 &\coloneqq \Arch(b_3^{-1}, a_4^{-1}) \\
  A_4 &\coloneqq \Arch(b_4^{-1}, a_1^{-1})
\end{assemble}
```
完全免冗余顶点，编译期通过 $w_1 = 0$ 定向校验并精确算出 $f=(0, 12, 9, 0)$、$\chi = -8$、闭可定向曲面 $\Sigma_5$。
