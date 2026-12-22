# TopoDraw Language Specification (v1.1)

> **Document Status**: Normative Engineering Specification (v1.1-final)  
> **Reference Implementation Stack**: Python 3.11+ & Lark (`parser="lalr", lexer="contextual"`)  
> **Target Audience**: Parser Engineers (Python + Lark), Static Analyzer & IR Lowering Engineers, Geometric Realization & HLR/Vector Rendering Backend Engineers  
> **Core Principle**: *Valid-LaTeX-is-Valid-Topo* — Topology, Geometry, and Style strictly decoupled across a three-stage compiler pipeline.

---

## 1. 设计哲学与架构映射 (Design Philosophy & Architecture)

**TopoDraw** 面向低维与几何拓扑学研究与出版制图，借鉴 Penrose 的“语义—样式—布局分离”范式，将几何拓扑绘图拆分为严格解耦的三层编译管线。源语言只负责声明**纯组合与微分拓扑关系**（零 3D 坐标、零视觉属性）；所有几何实现、内蕴测地拉直、相机位姿优化与光影/线稿投影均下沉至后端管线。

### 1.1 三层编译管线与边界

```mermaid
flowchart LR
    subgraph L1["Stage 1: Front-End & Topological Layer"]
        SRC["LaTeX-Native Source\n(.tex / topodraw env)"]
        LEX["Mode-Aware Lexer\n+ LaTeX Normalizer"]
        AST["Typed AST"]
        CHK["Static Topological\nType & Invariant Checker"]
        LOW["AST-to-IR Lowering"]
        SRC --> LEX --> AST --> CHK --> LOW
    end

    subgraph IR["Contract Boundary: Zero-3D Topological IR"]
        TIR["Topological IR (TIR v1.1)\nPantsGraph / Sign-HalfEdge / CWComplex /\nDehn-Thurston / PD-Code / ImmersionRef"]
    end

    subgraph L2["Stage 2: Geometric Realization Layer"]
        PANTS["C1/C2 Pants & Immersion\nParametric Synthesizer"]
        FLOW["Intrinsic Geodesic /\nCurve-Shortening Flow"]
        OPT["Auto-Camera & Handle\nEnergy Optimizer"]
        PANTS --> FLOW --> OPT
    end

    subgraph L3["Stage 3: Style & Projection Layer"]
        STYLE[".style Stylesheet\n(modern_shaded / immersion_xray / hatcher_bw)"]
        FEAT["Feature Extractor:\nSilhouettes / Boundaries /\nSelfInt / Submanifolds"]
        HLR["2.5D HLR Occlusion,\nWhite-Gap & Shading Engine"]
        OUT["Publication Vector Output\n(SVG / PDF / TikZ)"]
        OPT --> FEAT --> HLR --> OUT
        STYLE --> HLR
    end

    LOW --> TIR --> PANTS
```

### 1.2 三者职责边界与数据流契约

| 层级 | 输入 | 核心产物 | 允许出现的信息 | 严禁出现的信息 |
| :--- | :--- | :--- | :--- | :--- |
| **源语言层** (`topodraw` / `topofigure`) | `.tex` 源码 | 强类型 AST | 拓扑流形、连通和、切粘手术、曲线、映射类、三角剖分、沉浸模板名、语义角色 (`role`/`tag`)、面板结构 | 3D 坐标 $(x,y,z)$、颜色、线宽、虚实、光照、阴影、相机角度 |
| **组合拓扑 IR 层** (TIR) | 验证通过的 AST | 标准化 TIR DAG (JSON / Binary) | 裤子分解图 (PDG)、带定向翻转标记的半边网格 (Sign-HalfEdge)、Dehn-Thurston 坐标、自交前像曲线、补空间对偶图、PD Code、拓扑不变量 | 任何欧氏 3D 顶点缓冲、屏幕投影坐标、RGB 颜色或像素宽度 |
| **样式层** (`.style`) | TIR + 几何特征图元 | 矢量渲染指令集 (SVG / PDF / TikZ) | 特征线选择器、HLR 可见性伪状态 (`:visible`/`:hidden`)、交叉点白缝 (`gap_width`)、表面着色模型 (`flat`/`smooth_phong`)、相机能耗权重、顶点描边 | 修改拓扑连通性、增删流形边界或改变曲线同痕类 |

### 1.3 双模式 LaTeX 编译闭环

同一份 `\begin{topodraw} ... \end{topodraw}` 或 `\begin{topofigure} ... \end{topofigure}` 代码在 LaTeX 文档中支持两种无缝模式（通过 `\usepackage[mode=...]{topodraw}` 或环境可选参数控制）：

1. **`mode=source`（纯 LaTeX 数学排版模式）**：`topodraw.sty` 将环境展开为标准 `aligned` 数学公式块与标题框，全部拓扑算子由 `\DeclareMathOperator` / `\NewDocumentCommand` 排版为出版级数学公式，供论文审稿、源码附录或教学讲义直接阅读，无需外部编译器。
2. **`mode=render`（图形编译模式）**：`topodraw.sty` 通过内容哈希提取环境体并调用外部编译器 `topodrawc`（经 `--shell-escape` 或预编译缓存目录 `.topodraw-cache/`），输出矢量 PDF/SVG/TikZ 并原位插入文档。

---

## 2. 词法规范 (Lexical Specification)

TopoDraw 词法分析器采用**双态上下文词法（Dual-Mode Contextual Lexing）**：
- **`MATH_MODE`（默认态）**：扫描 `topodraw` 与 `panel` 环境体中的数学表达式。
- **`OPT_MODE`（选项态）**：在 `\begin{...}[`、`OP_MACRO[` 或 `VIEW_MACRO[` 之后进入，直至配对的 `]` 退出；专门解析 `key=value` 列表与平衡花括号 `{...}` 富文本。

### 2.1 保留字与内置宏分类（零 TeX 原语冲突）

所有内置命令均经 TeX/LaTeX2e/`amsmath`/`amssymb`/`mathtools`/`tikz` 原语冲突审计（实测 TeX Live 2025 零冲突）。**严禁**使用或重定义 `\show`、`\def`、`\let`、`\box`、`\copy`、`\span`、`\loop`、`\line`、`\circle`、`\vector`、`\mark`、`\split`、`\input`、`\read`、`\write` 以及 `amssymb` 的 `\Cap`/`\Cup` 等保留命令。

| 词法类别 (Token Class) | 保留宏 / 关键字 | LaTeX 排版展开 (`mode=source`) |
| :--- | :--- | :--- |
| **环境定界符** | `\begin{topodraw}`, `\end{topodraw}`, `\begin{topofigure}`, `\end{topofigure}`, `\begin{panel}`, `\end{panel}` | 数学对齐块 / 多面板图表容器 |
| **空间与流形符号 (`BB_SYMBOL` / `SIGMA_SYMBOL`)** | `\mathbb{R}`, `\mathbb{S}`, `\mathbb{T}`, `\mathbb{D}`, `\mathbb{B}`, `\mathbb{I}`, `\mathbb{K}`, `\mathbb{M}`, `\mathbb{R}P` (及 `\mathbb{RP}`, `\mathbb{R}\mathrm{P}`), `\Sigma` | 原生 `amssymb` / `amsmath` 排版 |
| **流形原语宏 (`OP_MACRO`)** | `\Point`, `\Points`, `\Annulus`, `\Pants`, `\KleinBottle`, `\MobiusBand`, `\Polygon`, `\PantsGraph` | `\operatorname{...}` |
| **拓扑手术、CW 与覆叠宏 (`OP_MACRO`)** | `\Glue`, `\Cut`, `\CapDisk`, `\Puncture`, `\Surgery`, `\Attach`, `\Quotient`, `\Cover`, `\Lift` | `\operatorname{...}` |
| **曲线与映射类宏 (`OP_MACRO`)** | `\Meridian`, `\MeridianDisk`, `\Longitude`, `\Equator`, `\Waist`, `\Cuff`, `\Bridge`, `\Core`, `\Curve`, `\Dehn`, `\Geodesic`, `\Relax` | `\Dehn` $\mapsto T$；其余 `\operatorname{...}` |
| **一维纽结、环链与辫宏 (`OP_MACRO`)** | `\Knot`, `\Link`, `\TorusKnot`, `\TorusLink`, `\Braid`, `\BraidClosure`, `\Mirror` | `\operatorname{...}` |
| **剖分与曲面图宏 (`OP_MACRO`)** | `\Triangulate`, `\LatticeTriangulate`, `\GeodesicMesh`, `\DualGraph`, `\SurfaceGraph`, `\Vertices`, `\Edges`, `\Faces` | `\operatorname{...}` |
| **三维实现与补空间宏 (`OP_MACRO`)** | `\Embed`, `\Immerse`, `\SelfInt`, `\Spine`, `\DeformationRetract`, `\PlanarDiagram`, `\MinimalCrossing` | `\operatorname{...}` |
| **视图与语义指令 (`VIEW_MACRO`)** | `\Render`, `\Annotate`, `\Focus`, `\Export`, `\Arrow` | `\operatorname{...}` (附可选 `[...]` 标注) |
| **类型名称宏 (`TYPE_MACRO`)** | `\Manifold`, `\CWComplex`, `\CurveManifold`, `\Surface`, `\SimpleClosedCurve`, `\TwoSidedCurve`, `\OneSidedCurve`, `\SpatialGraph`, `\Triangulation` | `\mathsf{...}` |
| **二元 / 前缀运算符** | `\coloneqq`, `:=`, `\#`, `\conn`, `\setminus`, `\sqcup`, `\amalg`, `\vee`, `\times`, `\circ`, `\partial`, `\sim`, `\in`, `\subset` | 原生 `amsmath` / `mathtools` 符号 |

### 2.2 LaTeX 符号归一化映射表

词法分析阶段在输出 Token 前执行确定性归一化，确保不同数学书写习惯映射到同一 Canonical Token：

| 源码写法（所有等价变体） | 归一化 Token | Canonical 语义 |
| :--- | :--- | :--- |
| `\coloneqq`, `:=` | `ASSIGN` | 不可变拓扑对象绑定 |
| `\#`, `\conn` | `OP_CONN` | 流形连通和 (Connected Sum) |
| `\setminus` | `OP_SETMINUS` | 补空间 / 集合差（**禁止**裸 `\`） |
| `\sqcup`, `\amalg` | `OP_DISJOINT` | 流形不交并 (Disjoint Union) |
| `\vee` | `OP_WEDGE` | 带基点空间的楔和 (Wedge Sum，输出 `CWComplex`) |
| `\times` | `OP_TIMES` | 笛卡尔乘积流形 |
| `\circ` | `OP_COMPOSE` | 映射类复合 |
| `\partial` | `KW_PARTIAL` | 边界提取算子 |
| `\sim` | `OP_EQUIV` | 粘合等价关系 |
| `\in`, `:` (仅在声明型注解中) | `TYPE_COLON` | 静态类型注解 |
| `\mathbb{R}P`, `\mathbb{RP}`, `\mathbb{R}\mathrm{P}` | `PRIM_RP` | 实射影空间基符号（配合 `^2` 得 $\mathbb{R}P^2$） |
| `\mathbb{D}`, `\mathbb{B}` | `PRIM_DISK` | 闭圆盘 / 闭球基符号（配合 `^2`, `^3`） |
| `\KleinBottle`, `\mathbb{K}` | `PRIM_KLEIN` | 抽象克莱因瓶 $N_{2,0}$ |
| `\MobiusBand`, `\mathbb{M}` | `PRIM_MOBIUS` | 抽象莫比乌斯带 $N_{1,1}$ |
| `\Spine`, `\DeformationRetract` | `OP_SPINE` | 3D 补空间的规范 1 维形变收缩骨架 |
| `\text{...}`, `\mathrm{...}` | `TEXT_LIT` | 标识符语义下标标签或数学标注文本 |
| `\\`, `;` | `STMT_SEP` | 语句结束符 |
| `&` | *(Trivia / Ignored)* | LaTeX `aligned` 列对齐符（零语义影响） |
| `%[^\n]*` | *(Comment / Ignored)* | LaTeX 行注释 |

### 2.3 标识符规则与结构化符号键 (SymbolKey)

在 `MATH_MODE` 中，标识符严格遵循 LaTeX 数学变量惯例，**禁止**出现裸 `snake_case`（如 `G_flat` 在 TeX 中会被解析为 $G_f \cdot l \cdot a \cdot t$），必须使用标准 LaTeX 花括号下标或文本标签：

- **基础标识符 (`IDENT_BASE`)**：
  1. 单拉丁字母：`[A-Za-z]`（如 `S`, `K`, `U`, `G`, `N`, `T`, `a`, `b`）
  2. 小写/大写希腊字母宏：`\alpha`, `\beta`, `\gamma`, `\delta`, `\epsilon`, `\varepsilon`, `\zeta`, `\eta`, `\theta`, `\vartheta`, `\iota`, `\kappa`, `\lambda`, `\mu`, `\nu`, `\xi`, `\pi`, `\rho`, `\sigma`, `\tau`, `\upsilon`, `\phi`, `\varphi`, `\chi`, `\psi`, `\omega`, `\Gamma`, `\Delta`, `\Theta`, `\Lambda`, `\Xi`, `\Pi`, `\Upsilon`, `\Phi`, `\Psi`, `\Omega`（注意 `\Sigma` 专用于曲面族 $\Sigma_{g,b}$）
  3. 花体/手写体及修饰单字母宏：`\mathcal{[A-Z]}`、`\mathscr{[A-Z]}`、`\mathfrak{[A-Za-z]}`、`\widetilde{[A-Za-z]}`、`\widehat{[A-Za-z]}`、`\tilde{[A-Za-z]}`、`\bar{[A-Za-z]}`（如 `\mathcal{T}`、`\mathcal{P}`、`\widetilde{S}`）
- **撇号 (`PRIME`)**：允许 0 个或多个 `'`（如 `S'`, `\beta''`, `\alpha_1'`），遵循 LaTeX 规则：带撇号标识符若要加幂次上标必须加括号 `(\beta')^2`，禁止 `\beta'^2`（避免 TeX `! Double superscript` 错误）。
- **下标与 Canonical SymbolKey 归一化**：
  - 支持单原子下标（`a_1`, `\alpha_i`, `S_2`）或花括号复合下标（`G_{\text{flat}}`, `K_{\text{imm}}`, `\mathcal{T}_{\text{geo}}`, `\alpha_{1,2}`）。
  - 合法的 `SINGLE_SCRIPT_ATOM` 仅包含**单个数字** `[0-9]`、**单个拉丁字母** `[A-Za-z]` 或**单个希腊字母宏**。多字符下标（如 `10`, `-1`, `2,1`, `\text{flat}`）**必须**用 `{...}` 包裹，与 TeX 引擎词法规则 100% 一致（可立即拦截 `a_10` 类 LaTeX 常见拼写错误）。
  - 在名称解析阶段，左值绑定被归一化为结构化键 `SymbolKey(base, sub_canonical, prime_count)`，例如 `G_{\text{flat}}` $\mapsto$ `SymbolKey("G", Some("text:flat"), 0)`，`\alpha_1'` $\mapsto$ `SymbolKey("\\alpha", Some("1"), 1)`。

### 2.4 注释、对齐、换行与防 LaTeX 宏冲突机制

1. **注释与空白**：`%` 至行尾为单行注释；空白字符与 LaTeX 对齐符 `&` 均作为 Trivia 忽略。
2. **语句边界**：每条语句以 `\\`（标准 LaTeX 换行符）或 `;` 终止；块内最后一条语句的终止符可省略。
3. **规避 LaTeX 保留字符与宏展开冲突的五大工程契约**：
   - **契约 A（禁用裸保留字符）**：绝不使用裸 `#`（改用 `\#` 或 `\conn`）、裸 `\`（改用 `\setminus`）、裸 `{}` 作集合或代码块（集合用 `\{ ... \}`，作用域用 `\begin{...} ... \end{...}`）。
   - **契约 B（`[...]` 选项下划线免疫）**：在 `\begin{topodraw}[style=modern_shaded]` 或 `\Immerse[model=figure_8](K, \mathbb{R}^3)` 中，`snake_case` 选项值包含 `_`。在 `topodraw.sty` 中，所有环境及 `OP_MACRO` / `VIEW_MACRO` 均通过 `xparse` (`\NewDocumentCommand` / `\NewDocumentEnvironment`) + `l3keys`/`pgfkeys` 捕获 `[...]` 可选参数，并在 `mode=source` 渲染选项标签时经 `\texttt{\detokenize{#1}}` 脱敏输出，彻底杜绝文本模式 `! Missing $ inserted` 与数学模式误下标。
   - **契约 C（`mode=render` 原文摘取，零宏展开污染）**：`mode=render` 模式下，`topodraw.sty` 使用 `verbatim`/LaTeX3 `filecontents`-style 原始字符流捕获环境体（不触发 TeX 宏展开），直接原样送入 `topodrawc` 词法分析器；`topodrawc` 也不允许用户在 `topodraw` 块内定义任意 `\newcommand` 动态宏（保持静态可解析性）。
   - **契约 D（Dehn Twist 唯一规范写法 `\Dehn_{\alpha}(\beta)`）**：为彻底消除与用户变量 `T`（如三角剖分、环面或变换名）的歧义，v1.1 继续强制统一写作 `\Dehn_{\alpha}(\beta)`（带幂次 `\Dehn_{\alpha}^{k}(\beta)`，不接受裸 `T_{\alpha}(\beta)` 简写）。在 `topodraw.sty` 的 `mode=source` 中，`\Dehn` 定义为 `\NewDocumentCommand{\Dehn}{O{}}{T...}`，因此在最终 LaTeX 论文中仍原生排版为经典记号 $T_{\alpha}(\beta)$。
   - **契约 E（平衡花括号透传）**：`BRACED_TEXT`（用于 `title={...}`）与 `TEXT_LIT`（`\text{...}`）采用括号深度计数器词法扫描，内部允许任意合法 LaTeX 数学片段（如 `title={Immersion $K \looparrowright \mathbb{R}^3$}`），词法器将其整体封装为不透明展示字符串，交给排版后端原样交由 TeX/MathJax/Typst 渲染标签。

---

## 3. 完整 EBNF 文法 (Complete Non-Left-Recursive EBNF)

本文法严格满足**无左递归（Zero Left Recursion）**、**显式运算符优先级分层**、**LL(1)/LALR(1) 与 PEG (`pest`) 双兼容**。在转换为 `pest` PEG 时，同一规则的备选项已按**最长匹配优先（Longest-Match First）**排列。

### 3.1 拓扑构造层与视图声明层文法 (`topodraw` / `topofigure` / `panel`)

```ebnf
(* ========================================================================== *)
(* 1. Top-Level Compilation Units                                             *)
(* ========================================================================== *)

program         ::= ( topodraw_block | topofigure_block )+ EOF ;

topodraw_block  ::= "\begin{topodraw}" opt_clause? stmt_list? "\end{topodraw}" ;

topofigure_block
                ::= "\begin{topofigure}" opt_clause?
                    figure_body
                    "\end{topofigure}" ;

figure_body     ::= topodraw_block* panel_block+ ;

panel_block     ::= "\begin{panel}" opt_clause? stmt_list? "\end{panel}" ;

(* ========================================================================== *)
(* 2. Option Clauses (Parsed in OPT_MODE)                                     *)
(* ========================================================================== *)

opt_clause      ::= "[" opt_list? "]" ;
opt_list        ::= opt_item ( "," opt_item )* ","? ;
opt_item        ::= OPT_KEY ( "=" opt_val )? ;
opt_val         ::= BRACED_TEXT
                  | OPT_NUMBER
                  | OPT_IDENT ;

(* ========================================================================== *)
(* 3. Statements                                                              *)
(* ========================================================================== *)

stmt_list       ::= stmt ( STMT_SEP stmt )* STMT_SEP? ;

stmt            ::= directive_stmt
                  | binding_stmt ;

directive_stmt  ::= VIEW_MACRO opt_clause? "(" arg_list? ")" ;

binding_stmt    ::= lvalue type_annot? ASSIGN expr ;

lvalue          ::= IDENT_BASE ( PRIME+ ( "_" script_arg )?
                               | "_" script_arg PRIME* )? ;

type_annot      ::= TYPE_COLON type_expr ;

(* ========================================================================== *)
(* 4. Type Expressions (Static Annotations)                                   *)
(* ========================================================================== *)

type_expr       ::= TYPE_MACRO ( "\langle" type_arg_list "\rangle"
                               | "(" type_arg_list ")" )? ;

type_arg_list   ::= type_arg ( "," type_arg )* ;
type_arg        ::= type_expr | NUMBER | expr ;

(* ========================================================================== *)
(* 5. Expressions (Strict Precedence Climbing, Zero Left Recursion)           *)
(*    Lowest -> Highest:                                                      *)
(*    \sim  <  \setminus  <  \#,\sqcup  <  \times  <  \circ  <  Unary < Post  *)
(* ========================================================================== *)

expr            ::= equiv_expr ;

equiv_expr      ::= diff_expr ( OP_EQUIV diff_expr )* ;

diff_expr       ::= sum_expr ( OP_SETMINUS sum_expr )* ;

sum_expr        ::= prod_expr ( ( OP_CONN | OP_DISJOINT ) prod_expr )* ;

prod_expr       ::= comp_expr ( OP_TIMES comp_expr )* ;

comp_expr       ::= unary_expr ( OP_COMPOSE unary_expr )* ;

unary_expr      ::= "-" unary_expr
                  | KW_PARTIAL ( "_" script_arg )? unary_expr
                  | postfix_expr ;

postfix_expr    ::= primary postfix_op* ;

postfix_op      ::= "_" script_arg
                  | "^" script_arg
                  | PRIME+
                  | "(" arg_list? ")"
                  | "\langle" arg_list "\rangle" ;

primary         ::= OP_MACRO opt_clause?
                  | BB_SYMBOL
                  | SIGMA_SYMBOL
                  | IDENT_BASE
                  | NUMBER
                  | TEXT_LIT
                  | set_lit
                  | tuple_lit
                  | interval_lit
                  | "(" expr ")" ;

arg_list        ::= expr ( "," expr )* ;

script_arg      ::= "{" arg_list "}"
                  | SINGLE_SCRIPT_ATOM ;

set_lit         ::= "\{" arg_list? "\}" ;
tuple_lit       ::= "\langle" arg_list "\rangle" ;
interval_lit    ::= "[" expr "," expr "]" ;

(* ========================================================================== *)
(* 6. Lexical Terminals (Regular Definitions)                                 *)
(* ========================================================================== *)

STMT_SEP        ::= "\\\\" | ";" ;
ASSIGN          ::= "\coloneqq" | ":=" ;
TYPE_COLON      ::= "\in" | ":" ;
OP_EQUIV        ::= "\sim" ;
OP_SETMINUS     ::= "\setminus" ;
OP_CONN         ::= "\#" | "\conn" ;
OP_DISJOINT     ::= "\sqcup" | "\amalg" ;
OP_TIMES        ::= "\times" ;
OP_COMPOSE      ::= "\circ" ;
KW_PARTIAL      ::= "\partial" ;
PRIME           ::= "'" ;

BB_SYMBOL       ::= "\mathbb{R}\mathrm{P}" | "\mathbb{RP}" | "\mathbb{R}P"
                  | "\mathbb{R}" | "\mathbb{S}" | "\mathbb{T}"
                  | "\mathbb{D}" | "\mathbb{B}" | "\mathbb{I}"
                  | "\mathbb{K}" | "\mathbb{M}" ;

SIGMA_SYMBOL    ::= "\Sigma" ;

OP_MACRO        ::= "\LatticeTriangulate" | "\DeformationRetract"
                  | "\MinimalCrossing"    | "\PlanarDiagram"
                  | "\GeodesicMesh"       | "\SurfaceGraph"
                  | "\KleinBottle"        | "\Triangulate"
                  | "\MobiusBand"         | "\PantsGraph"
                  | "\DualGraph"          | "\Longitude"
                  | "\Meridian"           | "\Puncture"
                  | "\Geodesic"           | "\Vertices"
                  | "\CapDisk"            | "\Annulus"
                  | "\Immerse"            | "\Polygon"
                  | "\Surgery"            | "\SelfInt"
                  | "\Bridge"             | "\Points"
                  | "\Embed"              | "\Edges"
                  | "\Faces"              | "\Pants"
                  | "\Point"              | "\Relax"
                  | "\Spine"              | "\Waist"
                  | "\Curve"              | "\Core"
                  | "\Cuff"               | "\Dehn"
                  | "\Glue"               | "\Cut" ;

VIEW_MACRO      ::= "\Annotate" | "\Render" | "\Export" | "\Focus" ;

TYPE_MACRO      ::= "\SimpleClosedCurve" | "\TwoSidedCurve" | "\OneSidedCurve"
                  | "\Triangulation"     | "\SpatialGraph"  | "\Manifold"
                  | "\Surface" ;

IDENT_BASE      ::= ( "\mathcal{" [A-Z] "}" )
                  | ( "\mathscr{" [A-Z] "}" )
                  | ( "\mathfrak{" [A-Za-z] "}" )
                  | GREEK_MACRO
                  | [A-Za-z] ;

GREEK_MACRO     ::= "\varepsilon" | "\vartheta" | "\upsilon" | "\Upsilon"
                  | "\epsilon"    | "\lambda"   | "\Lambda"  | "\varphi"
                  | "\alpha"      | "\gamma"    | "\Gamma"   | "\delta"
                  | "\Delta"      | "\theta"    | "\Theta"   | "\kappa"
                  | "\omega"      | "\Omega"    | "\sigma"   | "\beta"
                  | "\zeta"       | "\iota"     | "\phi"     | "\Phi"
                  | "\psi"        | "\Psi"      | "\chi"     | "\eta"
                  | "\tau"        | "\rho"      | "\mu"      | "\nu"
                  | "\xi"         | "\Xi"       | "\pi"      | "\Pi" ;

SINGLE_SCRIPT_ATOM ::= GREEK_MACRO | [A-Za-z] | [0-9] ;
NUMBER          ::= [0-9]+ ( "." [0-9]+ )? ;
TEXT_LIT        ::= ( "\text" | "\mathrm" ) BRACED_TEXT ;

(* OPT_MODE terminals *)
OPT_KEY         ::= [A-Za-z] [A-Za-z0-9_-]* ;
OPT_NUMBER      ::= "-"? [0-9]+ ( "." [0-9]+ )? ;
OPT_IDENT       ::= [A-Za-z0-9_./-]+ ;
BRACED_TEXT     ::= "{" ( [^{}] | BRACED_TEXT )* "}" ;

(* Trivia (skipped in MATH_MODE; WHITESPACE & COMMENT also skipped in OPT_MODE) *)
%ignore         ::= [ \t\r\n]+ | "&" | "%" [^\r\n]* ;
```

> [!NOTE]
> **Lark / `pest` 工程落地要点**：
> 1. 在 `pest` 中，`OP_MACRO` 和 `GREEK_MACRO` 已按长度降序排列，避免前缀劫持（如 `\Points` 排在 `\Point` 前，`\LatticeTriangulate` 排在 `\Triangulate` 前，`\varepsilon` 排在 `\epsilon` 前）。
> 2. 在 Lark 中使用 `parser="lalr"` 且开启 `lexer="contextual"` 时，`OPT_KEY` / `OPT_IDENT` 仅在 `opt_clause` 内部激活，与 `MATH_MODE` 的单字母 `IDENT_BASE` 零冲突。
> 3. `interval_lit` 仅出现在 `primary` 中，绝不会在 `OP_MACRO` 后与 `opt_clause` 冲突（`OP_MACRO` 后的 `[` 总是规约到 `opt_clause`）。

---

### 3.2 独立样式层文法 (`.style` Stylesheet EBNF)

```ebnf
(* ========================================================================== *)
(* TopoDraw Style Sheet Grammar (.style) — Non-Left-Recursive                 *)
(* ========================================================================== *)

stylesheet      ::= ( import_stmt | preset_block | style_rule )* EOF ;

import_stmt     ::= "@import" STRING_LIT ";" ;

preset_block    ::= "@preset" STYLE_IDENT ( "extends" STYLE_IDENT )?
                    "{" style_rule* "}" ;

style_rule      ::= selector_list "{" decl_list? "}" ;

selector_list   ::= selector ( "," selector )* ;

selector        ::= selector_path attr_filter* pseudo_state* ;

selector_path   ::= STYLE_IDENT ( "." STYLE_IDENT )* ;

attr_filter     ::= "[" STYLE_IDENT "=" attr_val "]" ;
attr_val        ::= STRING_LIT | STYLE_IDENT | LATEX_REF ;

pseudo_state    ::= ":" STYLE_IDENT ;

decl_list       ::= decl+ ;
decl            ::= STYLE_IDENT ":" prop_val_list ";" ;

prop_val_list   ::= prop_val ( "," prop_val )* ;

prop_val        ::= func_val
                  | COLOR_HEX
                  | DIMENSION
                  | STYLE_NUMBER
                  | STRING_LIT
                  | STYLE_IDENT ;

func_val        ::= STYLE_IDENT "(" prop_val_list? ")" ;

(* Style Lexical Terminals *)
STYLE_IDENT     ::= [A-Za-z_] [A-Za-z0-9_-]* ;
LATEX_REF       ::= "\\" [A-Za-z]+ ( "_" ( "{" [^}]+ "}" | [A-Za-z0-9] ) )? ;
COLOR_HEX       ::= "#" ( [0-9A-Fa-f]{8} | [0-9A-Fa-f]{6} | [0-9A-Fa-f]{3} ) ;
DIMENSION       ::= "-"? [0-9]+ ( "." [0-9]+ )? ( "pt" | "px" | "mm" | "em" | "%" | "deg" ) ;
STYLE_NUMBER    ::= "-"? [0-9]+ ( "." [0-9]+ )? ;
STRING_LIT      ::= "\"" ( "\\" . | [^"\\] )* "\"" ;
%ignore         ::= [ \t\r\n]+ | "/*" .*? "*/" | "//" [^\r\n]* ;
```

---

## 4. 静态拓扑类型系统与检查规则 (Static Topological Type System)

TopoDraw 的类型检查器运行在 AST 阶段（几何生成之前），结合**名义子类型格（Nominal Subtyping Lattice）**与**编译期拓扑不变量描述符（Static Topological Descriptor）**，保证一切进入 IR 的构造均在数学上良定义。

### 4.1 类型层级结构

```mermaid
classDiagram
    class TopoObj
    class AmbientSpace["AmbientSpace&lt;n&gt;"]
    class Manifold["Manifold&lt;d&gt;"]
    class PointSet["PointSet (Manifold&lt;0&gt;)"]
    class CurveManifold["CurveManifold (Manifold&lt;1&gt;)"]
    class Surface["Surface (Manifold&lt;2&gt;)"]
    class OrientableSurface["OrientableSurface"]
    class NonOrientableSurface["NonOrientableSurface"]
    class Open3Manifold["Open3Manifold (Manifold&lt;3&gt;)"]

    class RealizedManifold["RealizedManifold&lt;d, A&gt;"]
    class EmbeddedManifold["EmbeddedManifold&lt;d, A&gt;"]
    class ImmersedManifold["ImmersedManifold&lt;d, A&gt;"]

    class Submanifold["Submanifold&lt;k, M&gt;"]
    class VertexSet["VertexSet&lt;M&gt;"]
    class CurveOn["CurveOn&lt;M&gt;"]
    class SimpleClosedCurve["SimpleClosedCurve&lt;M&gt;"]
    class TwoSidedCurve["TwoSidedCurve&lt;M&gt;"]
    class OneSidedCurve["OneSidedCurve&lt;M&gt;"]
    class EssentialArc["EssentialArc&lt;M&gt;"]
    class Graph["Graph&lt;M&gt;"]
    class SpatialGraph["SpatialGraph (Graph&lt;R3|Open3&gt;)"]
    class Triangulation["Triangulation&lt;S&gt;"]
    class PantsDecomposition["PantsDecomposition&lt;S&gt;"]

    class PlanarDiagram
    class MappingClass["MappingClass&lt;S&gt;"]

    TopoObj <|-- AmbientSpace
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

> **子类型协变规则**：
> - `OrientableSurface` $\prec$ `Surface` $\prec$ `Manifold<2>`；`NonOrientableSurface` $\prec$ `Surface` $\prec$ `Manifold<2>`
> - `TwoSidedCurve<S>` $\prec$ `SimpleClosedCurve<S>` $\prec$ `CurveOn<S>` $\prec$ `Submanifold<1, S>`
> - `OneSidedCurve<S>` $\prec$ `SimpleClosedCurve<S>` $\prec$ `CurveOn<S>`（仅当 `S : NonOrientableSurface` 时可实例化）
> - `EmbeddedManifold<d, A>` $\prec$ `RealizedManifold<d, A>`；`ImmersedManifold<d, A>` $\prec$ `RealizedManifold<d, A>`
> - 若 `M : RealizedManifold<2, R3>`，则 `M` 自动隐式向上投影提供底层抽象曲面 `underlying(M) : Surface`（以便在已实现曲面上直接构造曲线或三角剖分，并自动继承 `ambient`）。

### 4.2 静态类型属性描述符 (Static Trait Descriptor)

每个绑定符号在类型环境 $\Gamma$ 中关联一个元组 `TypeRecord(type, traits)`：

| 属性字段 | 适用类型 | 值域 | 编译期推导机制 |
| :--- | :--- | :--- | :--- |
| `dim` | `Manifold`, `RealizedManifold`, `Submanifold` | $\{0, 1, 2, 3\}$ | 构造原语直接赋值；乘积满足 $\dim(M_1 \times M_2) = \dim(M_1) + \dim(M_2)$ |
| `orientable` | `Manifold<d>`, `RealizedManifold` | `bool` | 连通和取逻辑与；`\Polygon` 检查粘合词是否存在同向边对 $(a, a)$；自粘合由 `orientation` 参数决定 |
| `closed` | `Manifold<d>` | `bool` | 等价于 `boundary_count == 0` |
| `boundary_count` | `Surface` | $\mathbb{N}$ | `\Sigma_{g,b} \mapsto b`；`$M_1 \# M_2 \mapsto b_1 + b_2$`；沿双侧闭曲线 `\Cut` $\mapsto b + 2$；沿单侧闭曲线 `\Cut` $\mapsto b + 1$ |
| `euler_char` ($\chi$) | `Surface` | $\mathbb{Z}$ | 可定向 $\chi = 2 - 2g - b$；不可定向 $\chi = 2 - k - b$；连通和 $\chi_1 + \chi_2 - 2$；多边形自动由顶点环算 $V - E + 1$ |
| `ambient` | `RealizedManifold`, `Submanifold`, `Open3Manifold` | `None \| Some(Ref)` | 抽象流形为 `None`；`\Embed`/`\Immerse` 设为 `Some(R3)`；曲面子流形设为 `Some(S_id)` |
| `map_kind` | `RealizedManifold` | `Embedding \| Immersion` | `\Embed` $\mapsto$ `Embedding`；`\Immerse` $\mapsto$ `Immersion` |
| `simple` | `CurveOn<S>` | `bool` | 规范生成器为 `true`；`\Curve(\mathbb{T}^2, (p,q))` 静态检查 $\gcd(|p|, |q|) = 1$ |
| `sidedness` | `SimpleClosedCurve<S>` | `TwoSided \| OneSided` | 在 `OrientableSurface` 上恒为 `TwoSided`；在 `NonOrientableSurface` 上由半边翻转链的模 2 奇偶和 $w_1([\gamma]) \in \mathbb{Z}_2$ 静态判定 |

### 4.3 形式化类型推导规则 (Inference Rules)

1. **连通和规则 (`T-ConnSum`)**：
$$\frac{\Gamma \vdash M_1 : \mathrm{Manifold}\langle d_1 \rangle \quad \Gamma \vdash M_2 : \mathrm{Manifold}\langle d_2 \rangle \quad d_1 = d_2 \in \{1, 2\}}{\Gamma \vdash M_1 \# M_2 : \mathrm{Manifold}\langle d_1 \rangle \;\text{with}\; \begin{cases} \text{orientable} = M_1.\text{orientable} \land M_2.\text{orientable} \\ \chi = M_1.\chi + M_2.\chi - 2 \;\;(\text{if } d_1=2) \\ b = M_1.b + M_2.b \end{cases}}$$

2. **Dehn Twist 规则 (`T-DehnTwist`)**：
$$\frac{\Gamma \vdash \alpha : \mathrm{TwoSidedCurve}\langle S_1 \rangle \quad \Gamma \vdash \beta : \mathrm{Submanifold}\langle 1, S_2 \rangle \quad S_1 \equiv S_2 \quad k \in \mathbb{Z}}{\Gamma \vdash \mathrm{Dehn}_{\alpha}^{k}(\beta) : \mathrm{type}(\beta) \;\text{with}\; \text{ambient} = S_1,\; \text{simple} = \beta.\text{simple},\; \text{sidedness} = \beta.\text{sidedness}}$$
*(注：Dehn twist 作为同胚映射保持曲线的简单性、闭性与单/双侧性，因此若 $\beta : \mathrm{SimpleClosedCurve}\langle S \rangle$，输出亦保持 `SimpleClosedCurve<S>`。)*

3. **$\mathbb{R}^3$ 嵌入合法性规则 (`T-EmbedR3`)**：
$$\frac{\Gamma \vdash M : \mathrm{Surface} \quad (M.\text{orientable} = \mathrm{true} \;\lor\; M.\text{closed} = \mathrm{false})}{\Gamma \vdash \mathrm{Embed}(M, \mathbb{R}^3) : \mathrm{EmbeddedManifold}\langle 2, \mathbb{R}^3 \rangle \;\text{with}\; \text{ambient}=\mathbb{R}^3,\; \text{map\_kind}=\mathrm{Embedding}}$$

4. **$\mathbb{R}^3$ 沉浸规则 (`T-ImmerseR3`)**：
$$\frac{\Gamma \vdash M : \mathrm{Surface} \quad \text{model} \in \mathrm{CompatibleImmersionModels}(M)}{\Gamma \vdash \mathrm{Immerse}[\text{model}](M, \mathbb{R}^3) : \mathrm{ImmersedManifold}\langle 2, \mathbb{R}^3 \rangle \;\text{with}\; \text{ambient}=\mathbb{R}^3,\; \text{map\_kind}=\mathrm{Immersion}}$$

5. **补空间规则 (`T-Complement`)**：
$$\frac{\Gamma \vdash A : \mathrm{AmbientSpace}\langle 3 \rangle \quad \Gamma \vdash X : \mathrm{RealizedManifold}\langle d, A' \rangle \cup \mathrm{Submanifold}\langle k, A' \rangle \quad A' \equiv A \quad d,k \le 2}{\Gamma \vdash A \setminus X : \mathrm{Open3Manifold} \;\text{with}\; \text{ambient}=A}$$

6. **平面图投影规则 (`T-PlanarDiagram`)**：
$$\frac{\Gamma \vdash G : \mathrm{SpatialGraph} \quad G.\text{ambient} \in \{\mathbb{R}^3, \mathrm{Open3Manifold}\}}{\Gamma \vdash \mathrm{PlanarDiagram}(G) : \mathrm{PlanarDiagram}}$$

### 4.4 编译期静态诊断与报错代码表

| 错误码 | 错误名称 | 触发条件示例 | 诊断信息与修复建议 |
| :--- | :--- | :--- | :--- |
| **`E101`** | `ForbiddenBareBackslash` | `R^3 \ K` | 禁止裸 `\`，请使用 `\setminus` |
| **`E102`** | `UnbracedMultiCharScript` | `a_10` 或 `\Sigma_2,1` | 多字符上下标必须用 `{...}` 包裹，以符合 LaTeX 语法 |
| **`E103`** | `DoubleSuperscript` | `\beta'^2` | 带撇号标识符直接接 `^` 在 LaTeX 中非法，请写作 `(\beta')^2` |
| **`E104`** | `UnsupportedDehnShorthand` | 未定义函数/变量 `T` 时写 `T_{\alpha}(\beta)` | v1.1 统一使用 `\Dehn_{\alpha}(\beta)` 表示 Dehn twist（其在 LaTeX `mode=source` 下自动排版为 $T_{\alpha}(\beta)$），避免与用户变量 `T` 冲突 |
| **`E201`** | `InvalidDehnTwistAxis` | 对莫比乌斯带核心曲线 `\Core(\mathbb{M})` 或自交曲线做 Dehn twist | Dehn twist 的轴曲线必须是**简单、闭合、双侧曲线** (`TwoSidedCurve`)；当前曲线 `sidedness=OneSided`（正则邻域为莫比乌斯带而非环面）或 `simple=false` |
| **`E202`** | `AmbientMismatch` | `\alpha \subset S_1`, `\beta \subset S_2`, 执行 `T_\alpha(\beta)` | 曲线所在宿主曲面不一致 (`S_1 != S_2`) |
| **`E203`** | `NonEmbeddableClosedSurface` | `\Embed(\KleinBottle, \mathbb{R}^3)` 或 `\Embed(\mathbb{R}P^2, \mathbb{R}^3)` | 闭不可定向曲面无法嵌入 $\mathbb{R}^3$（Alexander 对偶定理），请改用 `\Immerse[model=bottle\|figure_8]` 或 `\Immerse[model=boys_surface\|cross_cap]` |
| **`E204`** | `ComplementOfAbstractManifold` | `\mathbb{R}^3 \setminus \KleinBottle` | 不能对未指定空间实现（`ambient=None`）的抽象流形求 $\mathbb{R}^3$ 补空间，请先调用 `\Embed` 或 `\Immerse` |
| **`E205`** | `ConnectedSumDimensionMismatch` | `\mathbb{S}^1 \# \mathbb{T}^2` 或 `\mathbb{R}^3 \# \mathbb{T}^2` | 连通和要求两侧流形维度相等且 $d \in \{1, 2\}$ |
| **`E206`** | `IncompatibleBoundaryGluing` | 将 $\mathbb{S}^1$ 边界与开弧 $\mathbb{I}$ 粘合，或索引越界 `\partial_2 \Sigma_{2,1}` | 边界分量拓扑类型不匹配或边界索引超出 `1..boundary_count` |
| **`E207`** | `NonSimpleCutOrSurgery` | `\Cut(S, \gamma)` 中 `\gamma.simple == false`，或对单侧曲线调用 `\Surgery` | `\Cut` 要求简单闭曲线或正则嵌入弧；0-手术 `\Surgery` 要求双侧曲线 |
| **`E208`** | `InvalidPolygonWord` | `\Polygon\langle a, a, a \rangle` 或 `\Polygon\langle a^2, b \rangle` | 多边形边标签出现次数 $> 2$（非 2-流形分枝奇点）或幂次非 $\pm 1$ |
| **`E209`** | `InvalidTriangulationTopology` | 自定义面表存在非流形边（邻接面 $> 2$）、顶点 Link 非单圈或 $V-E+F \neq \chi(S)$ | 三角剖分未通过局部欧氏 Link 与 Euler 示性数校验 |
| **`E210`** | `AbstractGraphPlanarProjection` | 对未嵌入 $\mathbb{R}^3$ 的抽象图调用 `\PlanarDiagram` | `\PlanarDiagram` 要求 `SpatialGraph`（含三维上下交叉拓扑） |
| **`E211`** | `InvalidBraidWord` | `\Braid[strands=3]\langle \sigma_1, \sigma_3^{-1} \rangle` | Artin 辫群 $B_n$ 仅允许生成元下标 $1 \le i \le n-1$ |
| **`E212`** | `NonCoprimeTorusKnot` / `ComponentCountMismatch` | `\TorusKnot(2, 4)` 或 `\Link` 与分量数不匹配 | `\TorusKnot(p, q)` 要求 $\gcd(|p|, |q|) = 1$（否则改用 `\TorusLink`），且环链分量数须与声明一致 |
| **`E213`** | `IncompatibleDeformationRetract` | 对 Hopf 链补空间声明 `\DeformationRetract(U, \mathbb{S}^1 \vee \mathbb{S}^1 \vee \mathbb{S}^2 \vee \mathbb{S}^2)` | 目标 CW 复形同伦型与给定三维补空间不兼容 |
| **`E301`** | `StyleLeakageInTopology` | 在 `topodraw` 块中出现 `color=...`、`stroke_width=...`、`camera=...` | 拓扑构造层严禁视觉参数，请移至独立 `.style` 文件 |

---

## 5. 核心标准库原语与算子清单 (Standard Library Reference)

### 5.1 0D / 1D / 2D 基础空间与流形构造

| 语法原语 | 类型签名 | 拓扑不变量与语义说明 |
| :--- | :--- | :--- |
| `\mathbb{R}^2`, `\mathbb{R}^3`, `\mathbb{S}^3` | `AmbientSpace<n>` | 欧氏平面、欧氏三维空间、三维球面环境空间 |
| `\Point`, `\Points(n)`, `\mathbb{S}^0` | `PointSet` (`Manifold<0>`) | 单点、$n$ 个离散点、0 维球面（2 点） |
| `\mathbb{S}^1`, `\mathbb{I}` (或 `[0,1]`) | `CurveManifold` (`Manifold<1>`) | 单位圆周 (`closed=true`)、闭区间 (`closed=false, b=2`) |
| `\Sigma_{g,b}` | `OrientableSurface` | 亏格 $g \ge 0$、含 $b \ge 0$ 个边界分量的可定向紧曲面，$\chi = 2 - 2g - b$（简写 `\Sigma_g` 等价于 `\Sigma_{g,0}`） |
| `\mathbb{S}^2`, `\mathbb{T}^2`, `\mathbb{D}^2` | `OrientableSurface` | 分别为 $\Sigma_{0,0}$、$\Sigma_{1,0}$、$\Sigma_{0,1}$ 的规范别名 |
| `\Annulus`, `\Pants` | `OrientableSurface` | 分别为环带 $\Sigma_{0,2}$ 与裤子构件 $\Sigma_{0,3}$ |
| `N_{k,b}` | `NonOrientableSurface` | 含 $k \ge 1$ 个交叉帽与 $b \ge 0$ 个边界分量的不可定向紧曲面，$\chi = 2 - k - b$ |
| `\mathbb{R}P^2`, `\KleinBottle` (`\mathbb{K}`), `\MobiusBand` (`\mathbb{M}`) | `NonOrientableSurface` | 分别为 $N_{1,0}$、$N_{2,0}$、$N_{1,1}$ 的规范别名 |
| `M_1 \times M_2` | `Manifold<d1 + d2>` | 乘积流形（要求 $d_1 + d_2 \le 3$，如 `\mathbb{S}^1 \times \mathbb{S}^1 \cong \mathbb{T}^2$） |

### 5.2 基本多边形、裤子图与流形拓扑手术

| 语法原语 | 类型签名 | 拓扑不变量与语义说明 |
| :--- | :--- | :--- |
| `\Polygon\langle w_1, \dots, w_m \rangle` | `Surface` | 面向基本多边形按定向边词 $w_i \in \{e, e^{-1}\}$ 商粘合；编译期自动计算 $V, E, F, \chi$、边界数 $b$ 与可定向性（自动特化为 `OrientableSurface` 或 `NonOrientableSurface`） |
| `\PantsGraph(P, E)` | `OrientableSurface` | 显式以裤子集合 $P$ 与袖口配对边集 $E$ 拼接构造高亏格曲面 |
| `M_1 \# M_2` (或 `M_1 \conn M_2`) | `Manifold<d>` | 连通和；$d=2$ 时 $\chi = \chi_1 + \chi_2 - 2$，任一不可定向则结果不可定向 |
| `M_1 \sqcup M_2` | `Manifold<d>` | 不交并；$\chi = \chi_1 + \chi_2$ |
| `\partial M`, `\partial_i M` | `Manifold<d-1>` | 提取完整边界或第 $i$ 个边界分量（1-indexed） |
| `\Glue[orientation=reversing\|preserving, twist=k](M_1, c_1, M_2, c_2)` | `Surface` | 将边界分量 $c_1, c_2$ 粘合；支持自粘合 `M_1 \equiv M_2`（`orientation=preserving` 产生不可定向柄） |
| `\Cut(S, \gamma)` | `Surface` | 沿 `SimpleClosedCurve<S>` 或 `EssentialArc<S>` 切开曲面；双侧闭曲线产生 $+2$ 边界，单侧闭曲线产生 $+1$ 边界 |
| `\CapDisk(S, \partial_i S)` / `\Puncture(S, n)` | `Surface` | 用 $\mathbb{D}^2$ 封口第 $i$ 边界（$b \mapsto b-1$）/ 挖去 $n$ 个开圆盘（$b \mapsto b+n$） |
| `\Surgery(S, \gamma)` | `Surface` | 沿 `TwoSidedCurve<S>` 切开并对新产生的两条边界封口（2D 0-手术 / 压缩） |

### 5.3 曲面曲线、映射类群与内蕴测地拉直

| 语法原语 | 类型签名 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\Meridian(S, i)`, `\Longitude(S, i)` | `TwoSidedCurve<S>` | $\Sigma_{g,b}$ 第 $i$ 个把手的规范经线 $a_i$ 与纬线 $b_i$（$1 \le i \le g$），满足 $i(a_i, b_i) = 1$ |
| `\Waist(S, i)` | `TwoSidedCurve<S>` | 将前 $i$ 个把手与后 $g-i$ 个把手分离的分离曲线（$1 \le i < g$） |
| `\Cuff(S, i)` | `TwoSidedCurve<S>` | 平行于第 $i$ 个边界分量 $\partial_i S$ 的袖口曲线（$1 \le i \le b$） |
| `\Bridge(S, i, j)` | `TwoSidedCurve<S>` | 跨接把手 $i$ 与 $j$ 的 Lickorish 桥曲线（满足 $i(c_{ij}, b_i) = i(c_{ij}, b_j) = 1$） |
| `\Core(M)` | `OneSidedCurve<M>` 或 `TwoSidedCurve<M>` | `\MobiusBand` 的核心圆周（静态推断为 `OneSidedCurve`）或 `\Annulus` 核心圆周（`TwoSidedCurve`） |
| `\Curve(\mathbb{T}^2, (p, q))` | `TwoSidedCurve<T2>` (若 $\gcd=1$) / `CurveOn<T2>` | 环面 $(p,q)$ 同调曲线；当 $\gcd(|p|,|q|)=1$ 时自动提升为 `TwoSidedCurve` |
| `\Dehn[convention=right\|left]_{\alpha}^{k}(\beta)` | `type(\beta)` | 以 `TwoSidedCurve<S>` $\alpha$ 为轴的 $k$ 次 Dehn twist（默认 Farb-Margalit 右手约定；LaTeX `mode=source` 排版为 $T_{\alpha}^{k}(\beta)$）；不带 `(\beta)` 时返回 `MappingClass<S>`，支持 `\circ` 复合 |
| `\Geodesic(\gamma)` / `\Relax[flow=curve_shortening](\gamma)` | `type(\gamma)` | 标记曲线在几何实现层中运行内蕴测地线 / 曲线缩短流自动拉直（严格保同痕类） |

### 5.4 三角剖分与曲面图

| 语法原语 | 类型签名 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\LatticeTriangulate[m=M, n=N, shear=s, diag=pos\|neg](\mathbb{T}^2)` | `Triangulation<T2>` | 环面 $\mathbb{R}^2 / \Lambda$ 上的 $M \times N$ 6-正则组合三角剖分；`shear=s` 对网格施加 $SL(2,\mathbb{Z})$ Dehn 剪切，产生螺旋测地网格 |
| `\Triangulate[subdiv=k](S)` | `Triangulation<S>` | 对任意 `Surface` 自动生成平衡组合三角剖分 |
| `\Triangulate(S, V, F)` | `Triangulation<S>` | 显式顶点集 $V$ 与定向三角面表 $F$ 构造，静态验证流形性与 $\chi(S)$ |
| `\GeodesicMesh(\mathcal{T})` / `\Relax[flow=geodesic\|centroidal](\mathcal{T})` | `Triangulation<S>` | 保持组合拓扑不变，在几何层将剖分边松弛为内蕴测地线（`centroidal` 同时在内蕴度量下均匀化顶点分布） |
| `\DualGraph(\mathcal{T})` | `Graph<S>` | 三角剖分的 Poincaré 对偶图 |
| `\SurfaceGraph(S, V, E)` | `Graph<S>` | 嵌入曲面 $S$ 的一般 1 维图 |
| `\Vertices(X)`, `\Edges(X)`, `\Faces(X)` | `VertexSet<S>` / `Submanifold<1,S>` / ... | 提取图或三角剖分的 0/1/2 维骨架子对象 |

### 5.5 三维空间实现、补空间与平面图化简

| 语法原语 | 类型签名 | 拓扑语义说明 |
| :--- | :--- | :--- |
| `\Embed[layout=standard\|linear\|symmetric](M, \mathbb{R}^3)` | `EmbeddedManifold<2, R3>` | 可定向曲面或带边不可定向曲面（如 $\mathbb{M}$）的标准三维嵌入 |
| `\Immerse[model=...](M, \mathbb{R}^3)` | `ImmersedManifold<2, R3>` | 一般位置沉浸模板（v1.1 内置模板）：克莱因瓶支持 `bottle` / `figure_8` / `lawson`；$\mathbb{R}P^2$ 支持 `boys_surface` / `cross_cap` / `roman_surface`（一般 $N_{k,b}$ 交叉帽拼接沉浸留待后续扩展） |
| `\SelfInt(M_{\text{imm}})` | `SpatialGraph` (`Submanifold<1, M_imm>`) | 显式提取沉浸曲面的自交轨迹（双点曲线及 Boy's surface 三重点） |
| `\mathbb{R}^3 \setminus X` | `Open3Manifold` | 已实现流形或空间图在 $\mathbb{R}^3$ 中的补空间 |
| `\Spine(U)` / `\DeformationRetract(U[, target])` | `SpatialGraph` 或 `CWComplex` | 提取三维开流形 $U$ 的规范 1 维形变收缩空间图，或验证并构造向目标 CW 复形 `target` 的形变收缩（不匹配触发 `E213`） |
| `\Cover[sheets=n](S, C)` / `\Lift(\widetilde{S}, C, i)` | `OrientableSurface` / `TwoSidedCurve` | 构造 $n$-叶循环覆叠空间（按 Riemann–Hurwitz 自动推导 $g = 1 + n(g_0 - 1)$）并提取第 $i$ 条原像提升曲线 |
| `\Attach(X, e)` / `\Quotient(X, A)` / `X \vee Y` | `CWComplex` | 胞腔粘接（支持 `\MeridianDisk` 经圆盘与 1-胞腔弧）、子复形压扁商空间与楔和（全程自动验证欧拉示性数 $\chi$） |
| `\Knot`, `\Link`, `\TorusKnot`, `\TorusLink`, `\Braid`, `\BraidClosure`, `\Mirror` | `Knot` / `Link` / `Braid` | 一维纽结、多分量环链、环面结/链、Artin 辫群词、Alexander 闭辫及镜像对称 |
| `\PlanarDiagram(G)` | `PlanarDiagram` | 将 `SpatialGraph` 降维编码为带上下交叉符号的平面图（PD Code + 旋转系统） |
| `\MinimalCrossing(D)` | `PlanarDiagram` | 对 `PlanarDiagram` 执行 Reidemeister I–V 化简搜索最小交叉数平面图 |

### 5.6 视图声明与语义角色指令 (`VIEW_MACRO`)

| 指令 | 语义参数（零视觉数值） | 说明 |
| :--- | :--- | :--- |
| `\Render[role=..., tag=...](x_1, \dots)` | `role`: `primary \| context \| emphasis \| auxiliary \| shell`<br>`tag`: 任意语义标签（供 `.style` 的 `[tag=...]` 匹配） | 声明对象在当前面板中的语义层级与参与渲染 |
| `\Annotate[pos=auto, component=i](x, \text{...})` | `pos`: `auto \| along \| vertex`<br>`component`: 1-indexed 分量编号 | 为拓扑对象或指定分量绑定 LaTeX 数学标注文本，具体摆放由布局层无遮挡求解 |
| `\Focus(x)` | — | 提示自动相机优化器优先保证对象 `x` 的轮廓清晰度与非偶然相切 |
| `\Arrow(A, B[, \text{...}])` | — | 在多面板 `topofigure` 中声明从包含对象 `A` 的面板指向包含对象 `B` 的面板的映射/同伦箭头 |

---

## 6. AST $\to$ Topological IR 降级规范 (Lowering Specification)

Topological IR（简称 **TIR v1.1**）是前端与几何实现层之间的**唯一二进制/JSON 契约**。核心不变量：**TIR 中严禁出现任何 3D 欧氏坐标 $(x, y, z)$ 或像素/颜色信息**。

### 6.1 核心 IR 数据结构 Schema

```typescript
// ============================================================================
// TopoDraw Topological IR (TIR v1.1) — Canonical Schema (Zero 3D Coordinates)
// ============================================================================

type EntityId = string; // Deterministic SSA hash id, e.g. "ent_001"

interface IRProgram {
  ir_version: "1.1";
  entities: Record<EntityId, IREntity>;
  figures: IRFigure[];
}

type IREntity =
  | IRSurface
  | IRManifold3D
  | IRCurveOnSurface
  | IRSubmanifoldDisk
  | IRCWComplex
  | IRTriangulation
  | IRRealization
  | IRComplement3D
  | IRSpatialGraph
  | IRKnotLink
  | IRBraid
  | IRPlanarDiagram;

interface SurfaceInvariants {
  dim: 2;
  orientable: boolean;
  genus_or_crosscaps: number; // g (orientable) or k (non-orientable)
  boundary_count: number;
  euler_char: number;
}

// 1. Abstract 2-Manifold (Tagged Union of Combinatorial Representations)
interface IRSurface {
  kind: "Surface";
  id: EntityId;
  invariants: SurfaceInvariants;
  repr:
    | { format: "PantsDecompositionGraph"; data: PantsDecompositionGraph }
    | { format: "SignHalfEdgeMesh";        data: SignHalfEdgeMesh }
    | { format: "LatticeQuotient";         data: LatticeQuotient };
}

// 1a. Modular Pants Decomposition Graph (Primary IR for Orientable Sigma_{g,b})
interface PantsDecompositionGraph {
  // Base degenerate flag for chi >= 0 (S^2, T^2, D^2, Annulus) or standard chi < 0 pants
  base_topology: "pants_assembly" | "sphere" | "torus" | "disk" | "annulus";
  pants: Array<{
    pant_id: number;
    cuffs: [number, number, number]; // 3 oriented boundary cuffs (local UV chart ids)
    orientation: 1 | -1;
  }>;
  seams: Array<{
    seam_id: number;
    cuff_a: [number, 0 | 1 | 2];     // [pant_id, cuff_slot]
    cuff_b: [number, 0 | 1 | 2];
    orientation_reversing: boolean;  // true => orientable gluing
    twist_param: number;             // integer Fenchel-Nielsen combinatorial twist
  }>;
  open_boundaries: Array<{
    boundary_index: number;          // 1-indexed \partial_i
    pant_id: number;
    cuff_slot: 0 | 1 | 2;
  }>;
}

// 1b. Non-Orientable-Capable Sign-Decorated Half-Edge Mesh (Generalized Combinatorial Map)
interface SignHalfEdgeMesh {
  vertices: Array<{ v_id: number; intrinsic_uv?: [string, string] }>; // optional exact rational Q^2
  faces: Array<{ f_id: number; edge_start: number }>;
  half_edges: Array<{
    he_id: number;
    origin: number;
    twin: number | null;             // null => topological boundary edge
    next: number;
    prev: number;
    face: number | null;
    // CRITICAL: true iff local chart orientation flips when crossing to twin!
    // Enables unified representation of Mobius, Klein bottle, RP^2 and O(|gamma|) w_1 check.
    orientation_flip: boolean;
  }>;
}

// 1c. Exact Flat-Torus Lattice Quotient R^2 / Lambda
interface LatticeQuotient {
  m: number;
  n: number;
  period_matrix: [[number, number], [number, number]]; // det = +1, encodes Dehn shear
  mesh: SignHalfEdgeMesh;
}

// 2. Curve on Surface (Dehn-Thurston + Combinatorial Dual-Edge Sequence)
interface IRCurveOnSurface {
  kind: "CurveOnSurface";
  id: EntityId;
  host_surface: EntityId;
  simple: boolean;
  closed: boolean;
  sidedness: "TwoSided" | "OneSided";
  // Exact representation on PantsDecompositionGraph (for Sigma_{g,b})
  dehn_thurston?: Array<{
    seam_or_cuff_id: number;
    intersection_m: number;          // m_i >= 0
    twist_t: number;                 // t_i in Z
  }>;
  // Exact combinatorial crossing sequence on SignHalfEdgeMesh (for general/non-orientable)
  normal_edge_path?: Array<{
    he_id: number;
    crossing_order: number;          // relative order along edge to lock isotopy
  }>;
  relax_flow: "none" | "geodesic" | "curve_shortening";
}

// 3. Combinatorial Triangulation on Surface
interface IRTriangulation {
  kind: "Triangulation";
  id: EntityId;
  host_surface: EntityId;
  mesh: SignHalfEdgeMesh;
  // Intrinsic barycentric chart attachment (zero 3D coords)
  chart_binding: "lattice_uv" | "pants_uv" | "intrinsic_metric";
  relax_mode: "none" | "geodesic" | "centroidal";
}

// 4. R^3 Embedding / Immersion Descriptor (Symbolic Template + Explicit Self-Intersection)
interface IRRealization {
  kind: "Realization";
  id: EntityId;
  source_manifold: EntityId;
  ambient: "R3";
  map_kind: "Embedding" | "Immersion";
  template_id: string;               // e.g. "handlebody_standard", "klein_figure8", "rp2_boys"
  template_params: Record<string, string | number | boolean>;
  self_intersections: Array<{
    locus_id: string;
    locus_type: "DoubleCurve" | "PinchPoint" | "TriplePoint";
    // Preimage curves/points on source_manifold so Layer 2 tracks self-intersections exactly
    preimage_refs: [string, string];
  }>;
}

// 5. 3D Complement & Spatial Graph
interface IRComplement3D {
  kind: "Complement3D";
  id: EntityId;
  ambient: "R3";
  obstacle: EntityId;                // Must reference IRRealization
  components: Array<{
    region_id: string;
    bounded: boolean;
    homotopy_spine_type: string;     // e.g. "solid_torus_2_1_cable", "exterior_handle_loop"
  }>;
}

interface IRSpatialGraph {
  kind: "SpatialGraph";
  id: EntityId;
  ambient: EntityId | "R3";
  vertices: Array<{ v_id: number; degree: number }>;
  edges: Array<{ e_id: number; u: number; v: number }>;
  // Spatial knotting/linking invariant (still zero 3D coords)
  spatial_encoding: {
    format: "PDCode" | "GaussCode" | "TemplateDualSpine";
    pd_crossings?: PDCrossing[];
    source_complement?: EntityId;
  };
}

// 6. Planar Diagram (PD Code + Rotation System)
interface PDCrossing {
  crossing_id: number;
  // Standard counter-clockwise arc tuple starting from incoming under-strand:
  // [in_under, out_right, out_under, in_left]
  arcs: [number, number, number, number];
  sign: 1 | -1;                      // right-hand crossing writhe
}

interface IRPlanarDiagram {
  kind: "PlanarDiagram";
  id: EntityId;
  source_graph: EntityId;
  minimized: boolean;
  crossing_number: number;
  vertices: Array<{ v_id: number; cyclic_arcs: number[] }>; // planar rotation system
  crossings: PDCrossing[];
  faces: number[][];                 // counter-clockwise boundary half-arc cycles
}

// 7. Figure & Panel View IR
interface IRFigure {
  layout: string;                    // e.g. "1x1", "1x3"
  style_preset: string;              // e.g. "hatcher_bw", "modern_shaded"
  style_override_path?: string;
  panels: Array<{
    title_latex?: string;
    style_preset?: string;
    items: Array<{
      entity: EntityId;
      role: "primary" | "context" | "emphasis" | "auxiliary";
      tags: string[];
      label_latex?: string;
    }>;
  }>;
}
```

### 6.2 关键算子降级算法规范

1. **`\Sigma_{g,b}` $\to$ `PantsDecompositionGraph`**：
   - 当 $\chi = 2 - 2g - b < 0$ 时，生成标准链式裤子分解：包含 $P = 2g - 2 + b$ 个 `PantNode`、$S = 3g - 3 + b$ 条内部 `SeamEdge`（`orientation_reversing = true`）和 $b$ 个 `open_boundaries`。
   - 规范经线 `\Meridian(S, i)` 精确映射为第 $i$ 个把手环上的裤子袖口（`m = 0, t = 1` 在该袖口），纬线 `\Longitude(S, i)` 映射为穿过该袖口一次的正规曲线（`m = 1, t = 0`）。
   - 特殊情况 $\chi \ge 0$（$\mathbb{S}^2, \mathbb{T}^2, \mathbb{D}^2, \Sigma_{0,2}$）使用 `base_topology` 标记直连标准 UV 参数化基底。

2. **`\Polygon\langle w_1, \dots, w_m \rangle` $\to$ `SignHalfEdgeMesh`**：
   - 构造单个 $m$-边形面及其 $m$ 条有序内半边 `he[0..m-1]`。
   - 按边标签分组配对：
     - 若标签 $e$ 仅出现一次，则 `twin = null`（标记为边界边，累加边界圆周数）。
     - 若标签 $e$ 以相反方向 $(e, e^{-1})$ 出现，互设 `twin` 且 `orientation_flip = false`。
     - 若标签 $e$ 以相同方向 $(e, e)$ 出现，互设 `twin` 且 **`orientation_flip = true`**，置 `orientable = false`。
   - 沿 `next`/`twin` 追踪所有顶点等价环计数 $V$，校验 $E = m/2 + b_{\text{edge}}/2$ 与 $\chi = V - E + 1$，据此分类识别对应标准曲面（如 $\langle a, b, a, b^{-1} \rangle \implies V=1, E=2, F=1, \chi=0, \text{orientable}=\text{false} \implies N_{2,0}$ 克莱因瓶）。

3. **连通和 `M_1 \# M_2` 降级**：
   - 在 `PantsDecompositionGraph` 表示下：向 $M_1, M_2$ 各自插入一个穿孔裤子（等价于打开 1 个 `open_boundary`），再以一条 `orientation_reversing = true` 的新 `SeamEdge` 连接二者。
   - 在 `SignHalfEdgeMesh` 表示下：从 $M_1, M_2$ 各自删除一个三角面，沿新产生的 3-边边界环反向缝合 `twin`（保持每个原有半边的 `orientation_flip` 不变）。

4. **Dehn Twist `\Dehn_{\alpha}^{k}(\beta)` 降级（纯组合无 3D 运算）**：
   - **快速路径（裤子袖口轴）**：若 $\alpha$ 是 `PantsDecompositionGraph` 的第 $i$ 条袖口曲线，直接将 $\beta$ 的 Dehn-Thurston 坐标更新为 $(m_i, t_i) \mapsto (m_i, t_i + k \cdot m_i)$，时间复杂度 $O(1)$。
   - **通用路径（任意双侧简单闭曲线）**：
     1. 将 $\alpha$ 与 $\beta$ 表示在同一 `SignHalfEdgeMesh` 的正规坐标（Normal Curve）下，先做 Bigon 消去使二者处于**最小相交位置**（$| \alpha \cap \beta | = i(\alpha, \beta)$）。
     2. 在每个相交点 $p \in \alpha \cap \beta$ 处，利用 $\alpha$ 沿线的局部一致定向图表计算代数切向符号 $\sigma(p) = \mathrm{sgn}(\dot\alpha \times \dot\beta)$，按右手（或左手）规则将 $\beta$ 切开并拼入 $|k|$ 圈平行于 $\alpha$ 的定向拷贝。
     3. 对结果路径执行组合 Bigon 消去（紧化代表元），写入新 `IRCurveOnSurface`。
     4. 若外层包裹 `\Geodesic(...)`，置 `relax_flow = "geodesic"`，交由 Layer 2 在曲面内蕴度量下执行 FlipOut / 曲线缩短流。

5. **`\Immerse`、`\SelfInt` 与 `\Spine(\mathbb{R}^3 \setminus K_{\text{imm}})` 降级**：
   - `\Immerse[model=figure_8](K, \mathbb{R}^3)` 校验 `K` 的不变量匹配 $N_{2,0}$，生成 `IRRealization(template_id="klein_figure8")`，并在 `self_intersections` 中写入 8 字形沉浸的双点圆周前像对 `(phi=0, phi=pi)`。
   - `\Spine(\mathbb{R}^3 \setminus K_{\text{imm}})` 查询 `klein_figure8` 模板的补空间胞腔分解对偶 1-骨架：有界内腔 $U_{\text{in}}$ 收缩为绕双点圆周缠绕两周的 $(2,1)$ 环面闭曲线 $C_{\text{in}}$，无界外腔 $U_{\text{ext}}$ 的紧核心收缩为穿过中心洞的轴环 $C_{\text{ext}}$，两者环绕数 $|\mathrm{lk}(C_{\text{in}}, C_{\text{ext}})| = 2$，降级为带初始 5 交叉 PD Code 的 `IRSpatialGraph`。

6. **`\MinimalCrossing(\PlanarDiagram(G))` 降级**：
   - 从 `IRSpatialGraph` 导出带旋转系统的初始 `IRPlanarDiagram`（PD Code）。
   - 迭代运行组合化简：消除 Reidemeister I 扭结环、消除 Reidemeister II 同号二边形、对含高阶顶点的空间图执行 Reidemeister IV/V 顶点滑移，直至达到局部/全局最小交叉数（例如 `klein_figure8` 补空间脊图化简为 4 交叉交错 Solomon 环链 $4_1^2$），并提取平面面环表 `faces` 供 Layer 2 执行无交叉弹簧/Tutte 平面布局。

---

## 7. 样式系统规范：统一支持线稿与立体明暗风 (Style System)

### 7.1 四类特征线选择器与渲染合成架构

Layer 3 渲染管线在相机优化完毕后，显式提取并分级渲染五类核心图元（Z-Order 由底至顶）：

1. **`Surface` / `Surface.Shading`**（底层表面填充：平涂白色遮挡层，或平滑/分级 3D 光影网格）
2. **`Submanifold.Face`**（可选着色三角面/区域高亮）
3. **`Submanifold.Curve` / `Submanifold.Edge` / `SpatialGraph.Edge` / `PlanarDiagram.Strand`**（按 HLR 切分为 `:visible` 与 `:hidden` 片段；交叉点按 `:over` / `:under` 切出白缝）
4. **`SelfIntersection` / `Boundary` / `Silhouette`**（自交双点线、流形边界线、视觉外轮廓与内洞轮廓线）
5. **`Submanifold.Vertex` / `SpatialGraph.Vertex` / `SelfIntersection.TriplePoint` / `Label`**（前景顶层：带白边描环的顶点与无遮挡 LaTeX 数学标签）

### 7.2 核心选择器、伪状态与属性总表

| 选择器 / 伪状态 | 核心可配置属性 | 说明 |
| :--- | :--- | :--- |
| `Canvas` | `background`, `padding`, `export_scale` | 画布背景与导出留白 |
| `Camera` | `projection` (`orthographic`\|`perspective`), `elevation_bias`, `avoid_tangency_weight`, `min_crossing_angle`, `handle_symmetry_weight` | 自动相机姿态与手柄朝向的能量函数权重 |
| `Surface.Shading` | `model` (`flat`\|`toon_stepped`\|`smooth_phong`\|`gradient_mesh`), `base_color`, `highlight_color`, `shadow_color`, `ambient_occlusion`, `rim_darkening`, `light_dir`, `opacity` | 决定线稿风（`flat` 纯白）还是立体风（`smooth_phong` 蓝白体积明暗 + 内洞 AO） |
| `Silhouette` | `stroke`, `stroke_width`, `line_join`, `line_cap` | $\mathbf{n} \cdot \mathbf{v} = 0$ 处的视觉外轮廓与环面内洞轮廓 |
| `Boundary` | `stroke`, `stroke_width`, `dash_array`, `visibility` | 流形边界 $\partial M$（支持 `:visible` 与 `:hidden` 差异样式） |
| `SelfIntersection` | `stroke`, `stroke_width`, `dash_array`, `gap_width` | 沉浸曲面双点线，自动区分可见段与被遮挡段 |
| `Submanifold.Curve`, `Submanifold.Edge` | `stroke`, `stroke_width`, `dash_array`, `visibility`, `clip_to_silhouette`, `gap_width`, `gap_color`, `arrow` | 附着在曲面上的曲线与三角剖分边 |
| `Submanifold.Vertex` | `shape` (`circle`\|`square`), `radius`, `fill`, `halo_color`, `halo_width`, `z_layer`, `silhouette_clamp` | 顶点圆点及白边描环（`silhouette_clamp: keep_visible` 保证轮廓线上的顶点完整覆盖于轮廓之上） |
| `PlanarDiagram.Strand`, `PlanarDiagram.Crossing` | `stroke`, `stroke_width`, `gap_width`, `gap_color`, `routing` (`smooth_bezier`\|`orthogonal`) | 平面图弧段与下穿处白缝宽度 |
| 伪状态 `:visible` / `:hidden` / `:over` / `:under` | *(修饰任意特征线选择器)* | 由 HLR 与交叉检测引擎自动注入 |
| 属性过滤 `[role=...]` / `[tag=...]` | `role` $\in$ `{primary, context, emphasis, auxiliary}` | 与源语言 `\Render[role=..., tag=...]` 解耦绑定 |

### 7.3 内置预设 1：`hatcher_bw.style`（Hatcher / Farb-Margalit 2.5D HLR 线稿风）

```css
/* Built-in Preset: Classic 2.5D HLR Black-and-White Publication Line Art */
@preset hatcher_bw {
  Canvas {
    background: #FFFFFF;
    padding: 8pt;
  }

  Camera {
    projection: orthographic;
    avoid_tangency_weight: 10.0;
    min_crossing_angle: 35deg;
    handle_symmetry_weight: 4.0;
  }

  /* Opaque white occluder — zero 3D shading */
  Surface.Shading {
    model: flat;
    base_color: #FFFFFF;
    opacity: 1.0;
  }

  Surface.Shading[role=context] {
    model: flat;
    base_color: #FFFFFF;
    opacity: 0.92;
  }

  /* Crisp solid silhouettes and boundaries */
  Silhouette:visible {
    stroke: #000000;
    stroke_width: 1.4pt;
    line_join: round;
  }

  Silhouette[role=context]:visible {
    stroke: #555555;
    stroke_width: 0.85pt;
  }

  Boundary:visible {
    stroke: #000000;
    stroke_width: 1.35pt;
  }

  Boundary:hidden {
    stroke: #444444;
    stroke_width: 0.85pt;
    dash_array: 3pt, 2.5pt;
  }

  /* Self-intersection locus (solid front, dashed occluded) */
  SelfIntersection:visible {
    stroke: #000000;
    stroke_width: 1.25pt;
    dash_array: 5pt, 2pt;
  }

  SelfIntersection:hidden {
    stroke: #555555;
    stroke_width: 0.85pt;
    dash_array: 2.5pt, 2.5pt;
  }

  /* Attached 1D submanifolds (meridians, longitudes, Dehn twist images) */
  Submanifold.Curve:visible {
    stroke: #000000;
    stroke_width: 1.3pt;
    line_cap: round;
  }

  Submanifold.Curve:hidden {
    stroke: #555555;
    stroke_width: 0.85pt;
    dash_array: 3pt, 2.5pt;
  }

  Submanifold.Curve[role=emphasis]:visible {
    stroke: #000000;
    stroke_width: 1.9pt;
  }

  Submanifold.Curve[role=auxiliary]:visible {
    stroke: #666666;
    stroke_width: 0.95pt;
    dash_array: 4pt, 2pt;
  }

  /* Explicit HLR white-gap at curve & spatial-graph crossings */
  Submanifold.Curve:under,
  SpatialGraph.Edge:under,
  PlanarDiagram.Strand:under {
    gap_width: 4.5pt;
    gap_color: #FFFFFF;
  }

  SpatialGraph.Edge:visible {
    stroke: #000000;
    stroke_width: 1.6pt;
    line_cap: round;
  }

  SpatialGraph.Edge:hidden {
    stroke: #444444;
    stroke_width: 1.1pt;
    dash_array: 3.5pt, 2.5pt;
  }

  PlanarDiagram.Strand {
    stroke: #000000;
    stroke_width: 1.6pt;
    routing: smooth_bezier;
  }

  Submanifold.Vertex,
  SpatialGraph.Vertex {
    shape: circle;
    radius: 2.2pt;
    fill: #000000;
    halo_color: #FFFFFF;
    halo_width: 1.0pt;
    z_layer: foreground;
  }

  Label {
    font_size: 10pt;
    color: #000000;
    halo_color: #FFFFFF;
    halo_width: 1.8pt;
  }
}
```

### 7.4 内置预设 2：`modern_shaded.style`（复现环面参考图的现代立体矢量明暗风）

针对所附环面参考图的视觉解构，该预设采用**平滑蓝白体积光影 + 环面内洞环境光遮蔽 (AO) + 深海军蓝粗外轮廓与内洞轮廓 + 背面网格完全隐藏 + 纤细深蓝测地网格线 + 带清晰白边描环的深色圆点顶点**：

```css
/* Built-in Preset: Modern Volumetric Vector Shading (Torus Reference Style) */
@preset modern_shaded {
  Canvas {
    background: #FFFFFF;
    padding: 10pt;
  }

  Camera {
    projection: perspective;
    elevation_bias: 34deg;
    avoid_tangency_weight: 8.0;
    handle_symmetry_weight: 6.0;
  }

  /* Smooth vector gradient-mesh / Phong shading with deep inner-hole AO */
  Surface.Shading {
    model: smooth_phong;
    base_color: #B7D2F0;
    highlight_color: #F4F9FF;
    shadow_color: #3E6FAE;
    specular_intensity: 0.42;
    specular_exponent: 18;
    ambient_occlusion: 0.48;       /* Deep steel-blue darkening inside torus hole */
    rim_darkening: 0.28;           /* Subtle shading roll-off toward silhouette */
    light_dir: vec3(-0.35, 0.55, 0.76);
    opacity: 1.0;
  }

  /* Bold deep-navy outer and inner-hole silhouettes */
  Silhouette:visible {
    stroke: #1B4074;
    stroke_width: 2.2pt;
    line_join: round;
    line_cap: round;
  }

  Boundary:visible {
    stroke: #1B4074;
    stroke_width: 2.0pt;
  }

  /* Completely hide back-facing geometry (no dashed hidden lines on shaded solid) */
  Boundary:hidden,
  Submanifold.Edge:hidden,
  Submanifold.Curve:hidden,
  Submanifold.Vertex:hidden {
    visibility: hidden;
  }

  /* Geodesic triangulation edges conforming smoothly to the front surface */
  Submanifold.Edge:visible,
  Submanifold.Curve:visible {
    stroke: #1D4B7A;
    stroke_width: 0.95pt;
    line_cap: round;
    clip_to_silhouette: true;
  }

  Submanifold.Curve[role=emphasis]:visible {
    stroke: #0F2B4D;
    stroke_width: 1.75pt;
  }

  /* Dark-navy vertices with crisp white outer halo stamped on top of silhouettes */
  Submanifold.Vertex:visible {
    shape: circle;
    radius: 2.5pt;
    fill: #132842;
    halo_color: #FFFFFF;
    halo_width: 1.4pt;
    z_layer: foreground;
    silhouette_clamp: keep_visible;
  }

  Label {
    font_size: 10pt;
    color: #132842;
    halo_color: #FFFFFF;
    halo_width: 2.0pt;
  }
}
```

---

## 8. 三个完整基准用例 (Benchmark Test Suite)

以下三个基准用例均同时满足：
1. **标准 LaTeX 编译合法性**（搭配 `amsmath`, `mathtools`, `amssymb` 与 `topodraw.sty` 可直接在 `mode=source` 排版为论文数学定义）；
2. **TopoDraw v1.1 EBNF 完整解析通过**；
3. **静态拓扑类型检查零错误通过**；
4. **拓扑层与样式层 100% 解耦**。

---

### 用例 1：Farb-Margalit 风格 $\Sigma_{2,1}$ 经纬线与 Dehn Twist $T_{\alpha}(\beta)$

#### 8.1.1 LaTeX 原生 TopoDraw 源码

```latex
\begin{topofigure}[layout=1x2, style=hatcher_bw]
  \begin{topodraw}
    % 构造亏格 2、含 1 个边界分量的可定向紧曲面 (chi = -3)
    S &\coloneqq \Sigma_{2,1} \\
    % 提取第 1、2 把手的规范经纬线与边界袖口曲线
    \alpha &\coloneqq \Meridian(S, 1) \\
    \beta  &\coloneqq \Longitude(S, 1) \\
    \alpha_2 &\coloneqq \Meridian(S, 2) \\
    \delta &\coloneqq \Cuff(S, 1) \\
    % 对双侧简单闭曲线 \alpha 施加右手 Dehn twist，并标记内蕴测地拉直
    \gamma &\coloneqq \Geodesic(\Dehn_{\alpha}(\beta))
  \end{topodraw}

  \begin{panel}[title={Canonical Curves $\alpha, \beta \subset \Sigma_{2,1}$}]
    &\Render[role=context](S) \\
    &\Render[role=auxiliary](\alpha_2, \delta) \\
    &\Render[role=primary, tag=twist_axis](\alpha) \\
    &\Render[role=emphasis, tag=source_curve](\beta) \\
    &\Annotate(\alpha, \text{$\alpha$}) \\
    &\Annotate(\beta, \text{$\beta$}) \\
    &\Annotate(\delta, \text{$\partial S$})
  \end{panel}

  \begin{panel}[title={Right-Handed Dehn Twist $T_{\alpha}(\beta)$}]
    &\Render[role=context](S) \\
    &\Render[role=auxiliary, tag=twist_axis](\alpha) \\
    &\Render[role=emphasis, tag=dehn_image](\gamma) \\
    &\Focus(\gamma) \\
    &\Annotate(\alpha, \text{$\alpha$}) \\
    &\Annotate(\gamma, \text{$T_{\alpha}(\beta)$})
  \end{panel}
\end{topofigure}
```

#### 8.1.2 静态类型检查与关键 IR 降级摘要

| 符号 | 静态推导类型 | 关键静态不变量 | TIR 降级核心表示 |
| :--- | :--- | :--- | :--- |
| `S` | `OrientableSurface` | `orientable=true, closed=false, b=1, chi=-3` | `PantsDecompositionGraph`: 3 个 `PantNode`, 4 条 `SeamEdge`, 1 个 `open_boundary` |
| `\alpha` | `TwoSidedCurve<S>` | `simple=true, closed=true, sidedness=TwoSided` | `dehn_thurston`: 袖口 1 上 `(m=0, t=1)` |
| `\beta` | `TwoSidedCurve<S>` | `simple=true, closed=true, sidedness=TwoSided` | `dehn_thurston`: 袖口 1 上 `(m=1, t=0)`，$i(\alpha, \beta)=1$ |
| `\gamma` | `TwoSidedCurve<S>` | 校验 `T-DehnTwist` 通过（`\alpha` 双侧且同属 `S`） | 袖口 1 上 $O(1)$ 更新为 `(m=1, t=1)`，`relax_flow="geodesic"` |

#### 8.1.3 样式绑定说明

直接绑定内置 `hatcher_bw`（无需额外覆写）；若需将 `\alpha` 与 `T_\alpha(\beta)` 区分着色用于幻灯片演示，仅需在外部 `.style` 追加：
```css
@preset farb_color extends hatcher_bw {
  Submanifold.Curve[tag=twist_axis]:visible { stroke: #C0392B; }
  Submanifold.Curve[tag=dehn_image]:visible { stroke: #1F618D; stroke_width: 2.0pt; }
}
```

---

### 用例 2：Hatcher 风格克莱因瓶补空间 $\mathbb{R}^3 \setminus K$ 空间图三联图

> **几何拓扑注记**：克莱因瓶 $K = N_{2,0}$ 闭且不可定向，依据规则 `E203` 不能嵌入 $\mathbb{R}^3$，必须先指定一般位置沉浸；此处选用 8 字形沉浸 `model=figure_8`，其双点轨迹为单个圆周 $\Gamma$，补空间 $\mathbb{R}^3 \setminus K_{\text{imm}}$ 包含两个连通开区域，其 1 维规范形变收缩骨架 $G$ 为环绕数 $|\mathrm{lk}(C_{\text{in}}, C_{\text{ext}})| = 2$ 的双分量空间环链（初始三维投影含 5 个交叉，经 `\MinimalCrossing` 消去 Reidemeister I 冗余扭转后化简为 4 交叉最小平面图 $4_1^2$）。将 `model=figure_8` 替换为 `model=bottle` 可零改动切换至经典酒瓶沉浸。

#### 8.2.1 LaTeX 原生 TopoDraw 源码

```latex
\begin{topofigure}[layout=1x3, style=hatcher_bw]
  \begin{topodraw}
    % 1. 由基本多边形构造抽象克莱因瓶 (自动推导: orientable=false, closed=true, chi=0)
    K &\coloneqq \Polygon\langle a, b, a, b^{-1} \rangle \\
    % 2. 显式指定 R^3 中的一般位置沉浸 (若写 \Embed 则触发 E203; 若省略则补空间触发 E204)
    K_{\text{imm}} &\coloneqq \Immerse[model=figure_8](K, \mathbb{R}^3) \\
    % 3. 显式提取双点自交圆周
    \Gamma &\coloneqq \SelfInt(K_{\text{imm}}) \\
    % 4. 构造三维补空间并提取规范 1 维形变收缩空间图
    U &\coloneqq \mathbb{R}^3 \setminus K_{\text{imm}} \\
    G &\coloneqq \Spine(U) \\
    % 5. 投影为平面图并经 Reidemeister 化简至最小交叉数
    G_{\text{flat}} &\coloneqq \MinimalCrossing(\PlanarDiagram(G))
  \end{topodraw}

  \begin{panel}[title={Immersion $K \looparrowright \mathbb{R}^3$}]
    &\Render[role=primary](K_{\text{imm}}) \\
    &\Render[role=emphasis, tag=self_int](\Gamma) \\
    &\Annotate(\Gamma, \text{$\Gamma$})
  \end{panel}

  \begin{panel}[title={Complement Spine $G \subset \mathbb{R}^3 \setminus K$}]
    &\Render[role=context](K_{\text{imm}}) \\
    &\Render[role=primary](G) \\
    &\Focus(G) \\
    &\Annotate(G, \text{$G$})
  \end{panel}

  \begin{panel}[title={Minimal Planar Diagram $G_{\text{flat}}$}]
    &\Render[role=primary](G_{\text{flat}}) \\
    &\Annotate(G_{\text{flat}}, \text{$G_{\text{flat}}$})
  \end{panel}
\end{topofigure}
```

#### 8.2.2 静态类型检查与关键 IR 降级摘要

| 符号 | 静态推导类型 | 关键静态不变量 | TIR 降级核心表示 |
| :--- | :--- | :--- | :--- |
| `K` | `NonOrientableSurface` | `orientable=false, closed=true, chi=0, ambient=None` | `SignHalfEdgeMesh`: 1 面 4 半边，$a$ 对 `orientation_flip=true`，$b$ 对 `false` |
| `K_{\text{imm}}` | `ImmersedManifold<2, R3>` | `ambient=R3, map_kind=Immersion` | `IRRealization(template_id="klein_figure8")`，含 1 条 `DoubleCurve` 前像对 |
| `\Gamma` | `SpatialGraph` | `ambient=K_imm` | 显式绑定 `locus_id="double_circle_0"` |
| `U` | `Open3Manifold` | 校验 `T-Complement` 通过 (`K_imm.ambient == R3`) | `IRComplement3D`: 2 区域 (`solid_torus_2_1_cable`, `exterior_axis_loop`) |
| `G` | `SpatialGraph` | `ambient=U` ($\subset \mathbb{R}^3$) | `IRSpatialGraph`: 2 闭合环组件，初始 5 交叉 PD Code |
| `G_{\text{flat}}` | `PlanarDiagram` | 校验 `T-PlanarDiagram` 通过 | `IRPlanarDiagram`: `minimized=true, crossing_number=4` (Solomon 环链 $4_1^2$) |

---

### 用例 3：复现参考图风格的立体环面三角剖分 ($\mathbb{T}^2$ + 测地拉直 + `modern_shaded`)

> **参考图拓扑逆向分析**：所附环面参考图为一个沿倾斜视角观察的光滑嵌入环面 $\mathbb{T}^2 \hookrightarrow \mathbb{R}^3$，表面覆盖一个所有顶点度数均为 6 的正则三角剖分（经向 3 格 $\times$ 纬向 6 格，共 $V=18, E=54, F=36$，$\chi = 18 - 54 + 36 = 0$），且经由 Dehn 剪切 `shear=1` 使三族测地网格线沿环面优雅螺旋缠绕；视觉上采用平滑蓝白立体着色与内洞环境光遮蔽、深海军蓝粗内外轮廓线、完全隐藏背面网格线，以及覆盖于轮廓之上的深色白边顶点。

#### 8.3.1 LaTeX 原生 TopoDraw 源码

```latex
\begin{topodraw}[style=modern_shaded, stylesheet={./styles/torus_geodesic.style}]
  % 1. 构造抽象环面并指定标准 R^3 光滑嵌入
  M &\coloneqq \Embed[layout=standard](\mathbb{T}^2, \mathbb{R}^3) \\
  % 2. 在环面平直商格上生成 3x6 6-正则组合三角剖分 (V=18, E=54, F=36, chi=0)
  %    shear=1 施加 SL(2,Z) 剪切，使三族剖分边沿环面螺旋缠绕
  \mathcal{T} &\coloneqq \LatticeTriangulate[m=3, n=6, shear=1, diag=pos](M) \\
  % 3. 在内蕴度量下对三角剖分执行测地拉直与重心均匀化
  \mathcal{T}_{\text{geo}} &\coloneqq \Relax[flow=geodesic](\mathcal{T}) \\
  % 4. 显式抽取 1-骨架边与 0-骨架顶点用于语义层级绑定
  E_{\text{mesh}} &\coloneqq \Edges(\mathcal{T}_{\text{geo}}) \\
  V_{\text{mesh}} &\coloneqq \Vertices(\mathcal{T}_{\text{geo}}) \\
  % 5. 语义渲染声明 (零颜色/阴影/线宽参数)
  &\Render[role=primary](M) \\
  &\Render[role=primary, tag=geodesic_net](E_{\text{mesh}}) \\
  &\Render[role=emphasis, tag=tri_nodes](V_{\text{mesh}})
\end{topodraw}
```

#### 8.3.2 配套样式文件 (`./styles/torus_geodesic.style`)

```css
/* Reproduces the attached volumetric shaded torus triangulation reference */
@preset torus_geodesic extends modern_shaded {
  Camera {
    projection: perspective;
    elevation_bias: 36deg;          /* Oblique elevated angle revealing central hole */
    avoid_tangency_weight: 6.0;
  }

  Surface.Shading {
    model: smooth_phong;
    base_color: #BFD8F3;            /* Soft ice-blue lit torus crest */
    highlight_color: #F5FAFF;       /* Bright glossy outer ridge band */
    shadow_color: #3A6DAA;          /* Deep steel-blue recessed inner core */
    ambient_occlusion: 0.52;        /* Prominent AO inside central torus hole */
    rim_darkening: 0.25;
  }

  Silhouette:visible {
    stroke: #1A3E6F;                /* Crisp thick dark-navy outer & inner hole rims */
    stroke_width: 2.3pt;
  }

  Submanifold.Edge[tag=geodesic_net]:visible {
    stroke: #1D4B7A;                /* Fine steel-blue surface-conforming geodesics */
    stroke_width: 0.95pt;
    clip_to_silhouette: true;
  }

  Submanifold.Edge[tag=geodesic_net]:hidden,
  Submanifold.Vertex[tag=tri_nodes]:hidden {
    visibility: hidden;             /* Clean solid appearance: no occluded back lines */
  }

  Submanifold.Vertex[tag=tri_nodes]:visible {
    shape: circle;
    radius: 2.6pt;
    fill: #132842;                  /* Deep navy solid dot */
    halo_color: #FFFFFF;            /* Crisp white outline separating dot from edges */
    halo_width: 1.5pt;
    z_layer: foreground;
    silhouette_clamp: keep_visible; /* Keep silhouette-grazing vertices unclipped */
  }
}
```

#### 8.3.3 静态类型检查与关键 IR 降级摘要

| 符号 | 静态推导类型 | 关键静态不变量 | TIR 降级核心表示 |
| :--- | :--- | :--- | :--- |
| `M` | `EmbeddedManifold<2, R3>` | `orientable=true, closed=true, chi=0, ambient=R3` | `IRRealization(template_id="torus_standard")` 关联 `IRSurface(base_topology="torus")` |
| `\mathcal{T}` | `Triangulation<M>` | 校验 `E209` 通过：$V=18, E=54, F=36$，全顶点度数 $=6$，$V-E+F=0$ | `IRTriangulation` + `LatticeQuotient(m=3, n=6, period_matrix=[[1,1],[0,1]])` |
| `\mathcal{T}_{\text{geo}}` | `Triangulation<M>` | 组合拓扑同构于 `\mathcal{T}` | `relax_mode="geodesic"`, `chart_binding="lattice_uv"`（零 3D 坐标，交由 Layer 2 内蕴测地求解器拉直） |
| `E_{\text{mesh}}`, `V_{\text{mesh}}` | `Submanifold<1, M>`, `VertexSet<M>` | `ambient=M` | 分别映射至 Layer 3 的 `Submanifold.Edge` 与 `Submanifold.Vertex` 渲染通道 |

> [!TIP]
> **风格零修改切换验证**：将用例 3 顶行的 `[style=modern_shaded, stylesheet=...]` 替换为 `[style=hatcher_bw]`，无需改动任何拓扑源码，即可立即得到带背面虚线隐藏网格与纯白底色的 Hatcher 经典黑白线稿版环面三角剖分图。
