# TopoDraw v1.1 绘图管线全流程技术文档：从一条 LaTeX 拓扑指令到一张出版级图片

本文档系统阐述 **TopoDraw v1.1** 的端到端编译与渲染管线，详细拆解用户书写的纯数学 LaTeX 拓扑指令（不含任何三维坐标、颜色、线宽或相机参数）是如何经过 **LaTeX 宏包桥接 → 编译器前端 → 零三维拓扑中间表示（TIR） → 几何综合与计算几何求解 → 样式解析与 2.5D/3D 混合渲染 → 多后端图像导出**，最终生成出版级 **SVG / TikZ / PDF / PNG** 图像的。

---

## 1. 核心架构理念与端到端总览

TopoDraw 本质上是一个**面向几何拓扑领域的领域特定语言（DSL）编译器 + 混合矢量/光栅图形渲染器**，其设计建立在三大核心原则之上：

1. **Valid-LaTeX-is-Valid-Topo 双模式哲学**  
   同一份 `.tex` 拓扑代码同时具备两种语义：在 `\usepackage[mode=source]{topodraw}` 下，它是合法的标准 LaTeX 数学定义公式；在 `\usepackage[mode=render]{topodraw}` 或 `topodrawc` 下，它被编译为几何拓扑插图。
2. **拓扑语义与视觉表现严格解耦**  
   `.tex` 源码只描述数学对象、拓扑手术、同伦/映射类群操作以及抽象语义角色（`role=primary|context|emphasis|auxiliary|shell` 与 `tag=...`）。所有视觉属性（光照、材质、线宽、虚线、颜色、相机偏置）必须独立存放在 `.style` 样式表中；编译器前端会在解析阶段通过 `E301` 静态拦截任何视觉泄露。
3. **Zero-3D 拓扑中间表示（TIR v1.1）**  
   前后端之间以完全不含 $(x, y, z)$ 浮点坐标的 **Zero-3D TIR** 为边界，仅保留欧拉示性数、裤子分解图、半边网格、Dehn–Thurston 坐标、晶格商矩阵、Artin 辫词、PD 交叉码等组合拓扑不变量，从而支持“同一份拓扑 IR 自由切换不同几何模板与视觉风格”。

### 端到端数据流全景图

```mermaid
flowchart TD
    SRC["LaTeX 拓扑源码 (.tex)\ntopodraw / topofigure 环境"]

    subgraph ENTRY["Stage 0: 入口触发与源码提取"]
        E1["topodraw.sty (mode=render)\n读取缓存或触发 write18"]
        E2["topodrawc precompile\n递归展开 input 并批量预编译"]
        E3["topodrawc render / Python API\n单图编译导出 SVG/TikZ/PDF/PNG"]
        E4["topodrawc serve (Live Studio)\nHTTP /api/render 实时出图"]
    end

    subgraph FRONT["Stage 1: 编译器前端 (compile_source)"]
        P["1.1 词法/语法分析 (parser.py)\nLark LALR(1) + 上下文词法器\n检查 E100-E103 & E301 视觉泄露"]
        AST["强类型 AST (Program)\nSymbolKey / BindingStmt / DirectiveStmt"]
        TC["1.2 静态拓扑类型检查 (typesys.py)\n子类型 DAG + 不变量推导\n检查 E104-E105, E200-E213"]
        LW["1.3 Zero-3D TIR 降级 (lowering.py)\n裤子分解 / 半边网格 / DT 坐标 / PD 码"]
        IR["IRProgram (TIR v1.1 JSON)\nentities + figures/panels/arrows"]
    end

    subgraph GEOM["Stage 2: 几何综合与计算几何求解 (geometry.py & mesh_ops.py)"]
        DISP["realize_panel_scene()\n场景模式自动分流"]
        G3D["3D 几何综合\nSDF + Dual Surface Nets\n参数浸入 / 测地松弛 / 纽结圆管"]
        MOPS["通用网格求解器 (mesh_ops.py)\nMöller 三角形自交 + 三重分支点\n3D 距离场 + 无碰撞中轴脊图松弛"]
        G2D["2D 专用几何综合\nPlanarDiagram2D / BraidDiagram2D\nFundamentalPolygon2D"]
        SCENE["PanelScene\nmeshes / curves / points / knot_tubes / 2D对象"]
    end

    STYLE["独立样式表 (.style)\nmodern_shaded / immersion_xray / hatcher_bw\n+ 自定义样式 (@preset extends)"]
    SENG["StyleRegistry -> StyleEngine\n级联规则匹配与优先级合并"]

    subgraph REND["Stage 3: 渲染管线 (renderer.py)"]
        LAY["多面板网格布局 & 面板间箭头\nrender_ir_figure()"]
        CAM["Camera3D + 视角能量优化\n_optimize_camera_angles()"]
        OCC["44x44 屏幕空间三角形 HLR 遮挡缓冲\nOcclusionBuffer"]
        RAST["Layer 1: 软光栅 Phong/AO/Rim 着色\nZ-Buffer + 透明玻璃菲涅尔合成 -> RGBA PNG"]
        HLR["Layer 2-4: 矢量提取与消隐\n亚三角形轮廓线 / 5步二分 HLR 切分\n3D 交叉白边断口 / 智能标签避让"]
        R2D["2D 专用面板渲染器\n平面图 / Artin 辫子 / 基本多边形"]
        RFIG["后端无关渲染树 (RenderedFigure)\nDrawRasterLayer / DrawPolyline / DrawCircle / DrawLabel / DrawArrow"]
    end

    subgraph OUT["Stage 4: 多后端输出"]
        SVG["export_svg() + tex_svg.py\nlatex + dvisvgm 批量矢量字形\n内联 Base64 PNG + SVG 矢量"]
        TIKZ["export_tikz()\nTikZ 矢量命令 + 外部 PNG 资产\n保留原生 LaTeX 公式节点"]
        PDF["pdflatex (standalone)\n紧凑裁剪矢量 PDF"]
        PNG["pdftoppm (-png -r dpi)\n高分辨率光栅 PNG 图片"]
    end

    SRC --> E1 & E2 & E3 & E4
    E1 & E2 & E3 & E4 --> P
    P --> AST --> TC --> LW --> IR
    IR --> DISP
    DISP --> G3D
    G3D <--> MOPS
    DISP --> G2D
    G3D & G2D --> SCENE
    STYLE --> SENG
    SCENE --> LAY
    SENG --> LAY
    LAY --> CAM --> OCC
    OCC --> RAST & HLR
    LAY --> R2D
    RAST & HLR & R2D --> RFIG
    RFIG --> SVG
    RFIG --> TIKZ
    TIKZ --> PDF --> PNG
```

---

## 2. Stage 0：LaTeX 指令如何进入编译管线（4 条入口路径）

TopoDraw 提供了 4 条进入核心编译渲染管线的入口，最终都会汇聚到 `compile_source()` 与 `render_ir_figure()`。

### 2.1 路径 A：LaTeX 论文原生宏包 `topodraw.sty`（双模式编译）

位于 [`latex/topodraw.sty`](../latex/topodraw.sty)，通过包选项切换行为：

- **源码公式模式 `\usepackage[mode=source]{topodraw}`**：
  - 将 `\Dehn`、`\Meridian`、`\Immerse`、`\Polygon`、`\LatticeTriangulate`、`\Spine` 等 50 余个算子宏注册为标准数学算子（其中 `\Dehn` 按 Farb–Margalit 惯例直接排版为 $T$，可选方括号参数经 `\topodraw@optbadge` 安全 `\detokenize` 后显示为下标，避免 `snake_case` 中的 `_` 触发 TeX 数学下标错误）。
  - `\begin{topodraw} ... \end{topodraw}` 和 `\begin{panel} ... \end{panel}` 直接展开为 `\[\begin{aligned} ... \end{aligned}\]`，完全不依赖 Python 即可正常编译出纯数学公式版论文。

- **出图渲染模式 `\usepackage[mode=render]{topodraw}`**：
  - 遇到顶层 `topodraw` 或 `topofigure` 环境时，调用核心宏 `\topodraw@emitrendered{#1}{#2}{#3}`：
    1. 递增图片计数器 `topodraw@fig`，构造缓存路径 `.topodraw-cache/\jobname-fig<N>.tex` 与源码转储路径 `.topodraw-cache/\jobname-fig<N>.src.tex`。
    2. **缓存命中分支**：若 `.topodraw-cache/\jobname-fig<N>.tex` 已存在，直接执行 `\resizebox{\linewidth}{!}{\input{\topodraw@cachefile}}` 将已生成的 TikZ 代码无缝嵌入正文。
    3. **即时编译分支（需 `pdflatex --shell-escape`）**：若缓存缺失，通过 TeX 文件输出流 `\newwrite\topodraw@srcout` 将环境原样 `\detokenize` 写入 `.src.tex`，随即通过 `\immediate\write18` 调用外部编译器：
       ```text
       topodrawc render "<srcfile>" --format tikz -o "<cachefile>" --asset-dir ".topodraw-cache/assets"
       ```
       若编译成功并生成了 `<cachefile>`，立即 `\input` 嵌入；若用户未开启 `--shell-escape`，则在 PDF 中插入友好的提示框，引导先执行 `topodrawc precompile`。

- **推荐的离线预编译工作流 `topodrawc precompile`**（[`topodraw/cli.py`](../topodraw/cli.py#L176-L198)）：
  - 针对不开启 `--shell-escape`（如 arXiv / Overleaf 标准编译）的场景，运行 `topodrawc precompile paper.tex`。
  - `extract_topodraw_blocks()` 会剥离 `%` 注释行，按文档出现顺序扫描所有 `\begin{topofigure}...\end{topofigure}` 与 `\begin{topodraw}...\end{topodraw}`，并递归展开 `\input{...}`（同时保留每个子文件的 `base_dir` 以便解析相对路径 `.style`）。
  - `_normalize_detokenized_tex()` 会修复 TeX `\detokenize` 在 `\mathbb {R}` 等控制字与 `{` 之间插入多余空格的问题。
  - 依次将第 `i` 个环境块编译为 `.topodraw-cache/<jobname>-fig{i}.tex` 及对应着色 PNG 资产 `.topodraw-cache/assets/<jobname>_fig{i}_*.png`。之后直接运行普通 `pdflatex paper.tex` 即可命中全部缓存。

### 2.2 路径 B：命令行单图工具 `topodrawc render`

位于 [`topodraw/cli.py`](../topodraw/cli.py#L107-L173)，用于直接从单个 `.tex` 文件产出图像：

```bash
topodrawc render examples/case1_dehn_twist.tex -o out.svg
topodrawc render examples/case1_dehn_twist.tex -o out.png --style hatcher_bw --dpi 300
topodrawc render examples/demo_render_mode.tex --index 2 -o torus.pdf
```

还提供调试辅助子命令：`topodrawc check`（仅做前端类型校验并打印符号不变量）、`topodrawc emit-ir`（输出 TIR v1.1 JSON）、`topodrawc check-style`（校验 `.style` 样式表语法）。

### 2.3 路径 C：Live Studio 本地交互式服务 `topodrawc serve`

位于 [`topodraw/server.py`](../topodraw/server.py)，启动零第三方依赖的 `ThreadingHTTPServer`，浏览器中编辑 LaTeX 源码并按 `Ctrl+Enter` 时，前端向 `POST /api/render` 发送 `{source, style}`，后端实时运行 `compile_source()` → `render_ir_figure()` → `export_svg()` + `export_tikz()` 并回传结果或精准编译报错信息。

### 2.4 路径 D：Python API 与工作台构建脚本

- [`topodraw/renderer.py`](../topodraw/renderer.py#L3413-L3470) 提供一步到位函数：`render_source_to_figure()`、`render_source_to_svg()`、`render_source_to_tikz()`。
- [`tools/build_preview.py`](../tools/build_preview.py) 批量遍历全部示例，同时编译出所有内置样式的 SVG、源码模式 PDF/PNG、TIR JSON 与静态诊断结果，构建 `preview/index.html` 静态展示工作台。

---

## 3. Stage 1：编译器前端（LaTeX 源码 → AST → 静态类型校验 → Zero-3D TIR）

前端入口为 `compile_source(source)`（[`topodraw/lowering.py`](../topodraw/lowering.py#L2155-L2161)），严格串行执行三个子阶段：

```python
ast = parse_topodraw(source)        # 1.1 解析
check_res = TypeChecker().check_program(ast)  # 1.2 静态拓扑类型检查
ir = lower_to_ir(ast, check_res)    # 1.3 降级为 Zero-3D TIR
```

### 3.1 词法与语法分析（`parser.py` & `topodraw.lark`）

1. **裸反斜杠预检（`_precheck_bare_backslash`）**  
   扫描源码（剔除 `%` 注释后），若出现后跟空白的裸反斜杠 `\`（如误把集合差写成 `R^3 \ K` 而非 `\setminus`），立刻抛出 `E101 ForbiddenBareBackslash`。
2. **Lark LALR(1) + 上下文词法器（Contextual Lexer）**  
   语法定义于 [`topodraw/grammar/topodraw.lark`](../topodraw/grammar/topodraw.lark)，启用 `propagate_positions=True` 保留精确行列号 `SourceSpan`。
   - **LaTeX 兼容词法忽略**：自动忽略空白、`&`（`aligned` 对齐符）和 `% ...` 行注释。
   - **上下文敏感的 `OPT_MODE`**：只在方括号 `[...]` 内激活 `OPT_KEY` / `OPT_ATOM` / `BRACED_TEXT`，既能自然解析 `model=figure_8`、`layout=1x2`，又能无冲突地包裹含嵌套花括号与公式的 `title={Canonical Curves $\alpha, \beta \subset \Sigma_{2,1}$}`。
   - **严格 LaTeX 上下标契约**：未加花括号的上下标仅允许单个原子（`SINGLE_SCRIPT_ATOM`），像 `a_10` 这样的多字符无括号下标会被捕获并报告 `E102 UnbracedMultiCharScript`；撇号后直接跟 `^`（如 `\beta'^2`）会报告 `E103 DoubleSuperscript`。
   - **无左递归的严格优先级攀升**（从低到高）：
     | 优先级 | 运算符 | AST 节点 / 语义 |
     | :---: | :--- | :--- |
     | 1（最低） | `\sim` | 拓扑等价 / 商关系 |
     | 2 | `\setminus` | 空间补集 / 去除子流形 |
     | 3 | `\#` / `\conn`, `\sqcup` / `\amalg`, `\vee` | 连通和、不交并、楔和 |
     | 4 | `\times` | 笛卡尔积（如 $\mathbb{S}^1 \times \mathbb{D}^2$） |
     | 5 | `\circ` | 映射类群元素复合 |
     | 6 | 一元 `-`, `\partial`, `\partial_i` | 定向反转、边界算子、第 $i$ 边界分量 |
     | 7 | 后缀 `_`, `^`, `'`, `(...)`, `\langle...\rangle` | 下标、上标/幂、撇号、函数调用、尖括号构造 |
     | 8（最高） | `\Op[...]`, `\mathbb{...}`, `\Sigma`, 标识符, 数字, `\text{...}`, `\{...\}`, `[a,b]` | 原子表达式 |
3. **AST 变换与视觉泄露拦截（`_TopoDrawTransformer`）**  
   将 Lark 语法树规约为 [`topodraw/ast_nodes.py`](../topodraw/ast_nodes.py) 中定义的不可变 dataclass：
   - 顶层结构：`Program` → `TopodrawBlock` / `TopofigureBlock(shared_blocks, panels)` → `BindingStmt` / `DirectiveStmt`（`\Render`、`\Annotate`、`\Focus`、`\Export`、`\Arrow`）。
   - 左值符号规范化为 `SymbolKey(base, sub, primes)`，例如 `G_{\text{flat}}` → `SymbolKey("G", "text:flat", 0)`，`\alpha_1'` → `SymbolKey("\\alpha", "1", 1)`。
   - **样式隔离防火墙**：在构建块、面板、指令与算子选项时调用 `_check_visual_leakage()`，如果出现 `_FORBIDDEN_VISUAL_OPT_KEYS` 中的任意键（`color`、`stroke`、`stroke_width`、`fill`、`opacity`、`shadow`、`shading`、`camera`、`camera_angle`、`light`、`light_dir`、`dash`、`dash_array`、`halo_color`、`halo_width`、`line_width`），立即在编译期抛出 **`E301 StyleLeakageInTopology`**。

### 3.2 静态拓扑类型系统与不变量校验（`typesys.py`）

[`topodraw/typesys.py`](../topodraw/typesys.py) 在生成任何三维几何之前，对整棵 AST 执行纯代数与组合拓扑级别的静态验证：

- **名义子类型层级（`_SUBTYPE_PARENTS`）**：
  - `TopoObj` 下分出 `AmbientSpace`、`Manifold`（含 `PointSet`、`CurveManifold`、`Surface` → `OrientableSurface`/`NonOrientableSurface`、`Manifold3D`、`Open3Manifold`）、`CWComplex`、`RealizedManifold`（含 `EmbeddedManifold`/`ImmersedManifold`，而 `Knot`/`Link` 同时是 `EmbeddedManifold` 与 `SpatialGraph` 的子类型，`Braid` 是 `RealizedManifold` 与 `SpatialGraph` 的子类型）、`Submanifold`（含 `VertexSet`、`CurveOn` → `SimpleClosedCurve` → `TwoSidedCurve`/`OneSidedCurve`、`EssentialArc`、`Graph` → `SpatialGraph`、`Triangulation`、`PantsDecomposition`）、`PlanarDiagram`、`MappingClass` 等。
- **拓扑不变量记录（`TypeRecord`）**：  
  每个表达式节点都会被推导并记录 `(kind, dim, orientable, closed, boundary_count, genus_or_crosscaps, euler_char, ambient, map_kind, simple, sidedness, host_surface, immersion_model, metadata)`。
- **作用域隔离**：  
  `TopofigureBlock` 中共享 `topodraw` 块绑定的符号会进入共享环境；每个 `panel` 拷贝一份共享环境独立校验（`commit=False`），因此不同子面板的局部变量不会互相污染。
- **核心数学不变量求解器**：
  - **基本多边形分析器（`analyze_polygon_word`）**：解析 `\Polygon\langle a, b, a, b^{-1} \rangle`，校验每条边标号至多出现 2 次（保证局部 2-流形性），通过并查集自动合并等价顶点计算 $V$，统计唯一边数 $E$ 与未配对边界分量数 $b$，得出精确的欧拉示性数 $\chi = V - E + 1$、可定向性（同号配对即不可定向）以及亏格/交叉帽数。
  - **Artin 辫词分析器（`analyze_braid_word`）**：解析生成元 $\sigma_i^{\pm 1}$、验证 $1 \le i \le n-1$，计算底层对称群置换、循环分解数（即闭辫链环分量数）与拧数（writhe）。
  - **纽结与链环目录（`KNOT_CATALOG` / `LINK_CATALOG`）**：内置 Rolfsen 素纽结（$0_1, 3_1, 4_1, 5_1, 5_2, 6_1, 6_2, 6_3, \dots$）与经典链环（Hopf、Solomon、Whitehead、Borromean 等）不变量表。
- **编译期错误诊断体系**：

| 错误码 | 名称 | 拦截的非法拓扑/语法行为示例 |
| :--- | :--- | :--- |
| `E100`–`E103` | 词法/语法错误 | 非法字符、裸反斜杠 `\`、未加括号的多字符上下标 `a_10`、双上标 `\beta'^2` |
| `E104`–`E105` | 符号与记法错误 | 非法 Dehn 缩写、未绑定标识符 |
| `E200` | 类型/参数错误 | 显式类型注解不匹配、参数个数错误、缺少维度上标、非法 `\Sigma` 下标 |
| `E201` | `InvalidDehnTwistAxis` | 试图沿单侧曲线（如 Möbius 带的 `\Core`）或非简单闭曲线施加 Dehn 扭转 |
| `E202` | `AmbientMismatch` | 环境空间维度/宿主曲面不匹配 |
| `E203` | `NonEmbeddableClosedSurface` | 试图将闭不可定向曲面（如 $\mathbb{R}P^2$、Klein 瓶）直接 `\Embed` 到 $\mathbb{R}^3$（提示改用 `\Immerse`） |
| `E204` | `ComplementOfAbstractManifold` | 对尚未实现于 $\mathbb{R}^3$ 的抽象流形求空间补集 $\mathbb{R}^3 \setminus M$ |
| `E205` | `ConnectedSumDimensionMismatch` / `LinkConnectedSumAmbiguous` | 不同维度流形做连通和，或对多分量链环做歧义连通和 |
| `E206` | `BoundaryIndexOutOfRange` / `IndexOutOfRange` | 边界分量、环柄编号或 `\Annotate[component=...]` 越界 |
| `E208` | `InvalidPolygonWord` | 边出现次数超过 2 或指数非 $\pm 1$ 的非法基本多边形粘合词 |
| `E210` | `AbstractGraphPlanarProjection` | 对未嵌入空间的抽象图直接求 `\PlanarDiagram` |
| `E211` | `InvalidBraidWord` | Artin 辫生成元越界或格式非法 |
| `E212` | `NonCoprimeTorusKnot` / `UnknownKnotOrLinkTemplate` | `\TorusKnot(p,q)` 中 $\gcd(p,q) \ne 1$（应使用 `\TorusLink`）或未知模板名 |
| `E213` | `IncompatibleDeformationRetract` | 补空间与目标形变收缩核不匹配 |
| `E301`–`E302` | `StyleLeakageInTopology` / `InvalidSemanticRole` / `StyleSyntaxError` | 在 `.tex` 拓扑层偷写颜色/线宽/相机参数、使用非法语义角色、`.style` 语法错误 |

### 3.3 Zero-3D 拓扑中间表示降级（`lowering.py` & `ir.py`）

类型检查通过后，`IRLowering`（[`topodraw/lowering.py`](../topodraw/lowering.py#L440-L2150)）将 AST 降级为 [`topodraw/ir.py`](../topodraw/ir.py) 中定义的纯数据 `IRProgram(ir_version="1.1", entities, figures)`。这一层**彻底不含三维坐标**，各类拓扑对象的组合编码方式如下：

- **可定向曲面 $\Sigma_{g,b}$ → `IRSurface(repr_format="PantsDecompositionGraph")`**：  
  当 $\chi = 2 - 2g - b < 0$ 时，`_build_sigma_pants(g, b)` 精确构造 $2g - 2 + b$ 条裤子（`PantNode`）；**首先**按 $0 - 1 - \dots - (N-1)$ 构造生成树缝合边（`SeamEdge`）确保连通，再从剩余自由袖口槽位中分配 $b$ 个开放边界（`OpenBoundaryRef`），最后将余下 $2g$ 个槽位两两缝合形成 $g$ 个环柄。
- **基本多边形 → `IRSurface(repr_format="SignHalfEdgeMesh")`**：  
  `_build_polygon_half_edge()` 通过并查集归并顶点，并为每条边建立带 `twin` 指针与 `orientation_flip` 布尔值的 `HalfEdge` 记录。
- **平坦环面晶格三角剖分 → `IRTriangulation` + `LatticeQuotient`**：  
  `_build_torus_lattice(m, n, shear, diag)` 生成 $m \times n$ 个有理内蕴坐标顶点 `[i/m, j/n]`、$2mn$ 个三角面和 $6mn$ 条半边；跨越经向环绕时按 `j_mod = (j + wraps * shear) % n` 施加 $SL(2,\mathbb{Z})$ Dehn 剪切，记录周期矩阵 `((1, shear), (0, 1))`。
- **循环覆叠空间 → `IRSurface(repr_format="SymmetricCoveringSurface")`**：  
  `\Cover[sheets=n](B, c)` 记录叶数 $n$、底曲面亏格 $g_{\text{base}}$、每臂环柄数 $g_{\text{base}} - 1$，并按 Riemann–Hurwitz 公式得出覆叠亏格 $g_{\text{cov}} = 1 + n(g_{\text{base}} - 1)$ 与 $\chi_{\text{cov}} = n\cdot \chi_{\text{base}}$。
- **曲面上的曲线与 Dehn 扭转 → `IRCurveOnSurface`**：  
  用 `DehnThurstonCoord(seam_or_cuff_id, intersection_m, twist_t)`、斜率 `slope=(p, q)` 以及松弛流标记 `relax_flow`（如 `"geodesic"`）表达。对曲线施加 $k$ 次右手 Dehn 扭转 $T_\alpha^k(\beta)$ 在 IR 层面仅是一次精确代数坐标更新（例如经线对纬线的一次扭转将 `(m=1, t=0)` 更新为 `(m=1, t=1)`）。
- **三维实现与补空间 / 脊图 / 自交轨迹**：  
  `\Embed` / `\Immerse` 产生 `IRRealization(template_id, template_params, self_intersections, container, spatial_relation)`；`\setminus` 产生 `IRComplement3D`；`\SelfInt` / `\Spine` 产生 `IRSpatialGraph`；`\MeridianDisk` 产生 `IRSubmanifoldDisk`；`\Attach` / `\Quotient` / `\vee` / `\DeformationRetract` 产生 `IRCWComplex`。
- **1D 纽结、链环、辫子与平面图**：  
  `\Knot` / `\Link` / `\TorusKnot` / `\TorusLink` / 连通和 `\#` / `\BraidClosure` 降级为 `IRKnotLink`（含 Rolfsen 编号、链接矩阵、PD 交叉码 `PDCrossing`）；`\Braid` 降级为 `IRBraid`；`\PlanarDiagram` / `\MinimalCrossing` 降级为 `IRPlanarDiagram`（其中 `\MinimalCrossing` 自动调用 `_reduce_pd_reidemeister()` 消除 Reidemeister I 扭结环）。
- **视图指令收集**：  
  每个 `panel` 内的 `\Render[role=..., tag=...]` 转为 `IRPanelItem`，`\Annotate` 把 LaTeX 标签挂载到对应 `IRPanelItem.label_latex` 或 `component_labels[idx]`，`\Focus` 写入 `panel.focus_entities`，`\Arrow(A, B, \text{label})` 自动解析起点与终点所在面板索引并写入 `IRFigure.arrows`（当存在箭头且未显式指定 `frame=box` 时，自动将 `show_frames` 设为 `False` 进入无框交换图风格）。

---

## 4. Stage 2：几何综合与计算几何求解器（TIR → `PanelScene`）

Stage 2 的核心入口是 [`topodraw/geometry.py`](../topodraw/geometry.py#L4810-L5645) 中的 `realize_panel_scene(ir, panel)`。它负责把无坐标的组合拓扑 IR 实例化为具体几何场景 `PanelScene`。

### 4.1 场景模式自动分流

函数首先检查当前面板内所有实体类型，自动路由到 4 种模式之一：

| 面板模式 (`scene.mode`) | 触发条件 | 产出几何容器 |
| :--- | :--- | :--- |
| `"braid"` | 全部为 `IRBraid` 或源自辫子/闭辫的 `IRPlanarDiagram` | `scene.braids: List[BraidDiagram2D]` |
| `"planar_diagram"` | 全部为 `IRPlanarDiagram` | `scene.planar_diagrams: List[PlanarDiagram2D]` |
| `"fundamental_polygon"` | 全部为 `SignHalfEdgeMesh` 格式的 `IRSurface` | `scene.polygons: List[FundamentalPolygon2D]` |
| `"3d"` | 其余所有 3D 曲面、曲线、CW 复形、纽结管道、补空间脊图等 | `scene.meshes`, `scene.curves`, `scene.points`, `scene.face_patches`, `scene.knot_tubes` |

### 4.2 3D 场景的耦合协调与两遍综合

在 `"3d"` 模式下，为了保证“附着在同一宿主曲面上的曲线/顶点/子午盘/自交线”以及“嵌套球体与实心环面/链环补空间形变收缩”严格共用同一三维坐标框架，函数采用**预扫描 + 两遍实现 + 耦合分组排版**：

1. **预扫描耦合关系**：识别 `deformation_retract` 与其障碍链环（存入 `coupled_link_geometry` 共享 3D 帧）以及所有 `container` 嵌套关系（创建共享的 `SphereFrame3D` 和 `TorusFrame3D`，例如把 Heegaard 实心环面精确嵌套进外部 $\mathbb{B}^3$ 球壳内）。
2. **Pass 1（宿主实体）**：先将所有显式渲染的 `IRSurface`、`IRManifold3D`、`IRRealization` 实例化为 `SurfaceMesh`，并缓存其隐式距离场（`genus_fields` / `sym_genus_fields`）与参考帧。
3. **Pass 2（附属与高阶对象）**：实例化 `IRCWComplex`、`IRSubmanifoldDisk`、`IRCurveOnSurface`、`IRKnotLink`、`IRSubSkeleton`、`IRTriangulation`、`IRSpatialGraph`（若其宿主曲面未显式渲染，也会在后台构建宿主网格与距离场供投影与计算使用）。
4. **耦合感知空间布局**：通过 `container_id` / `_root_container()` 对场景中的网格分组。属于同一嵌套/相切装配体的网格保持严格相对位置不变；只有相互完全独立的曲面组才会沿 $y$ 轴自动分层错开排布。

### 4.3 五大核心几何建模算法

#### ① 隐式有向距离场（SDF）+ 块裁剪 Dual Surface Nets（高亏格曲面 $\Sigma_{g,b}$）
针对任意双曲可定向曲面（$2g - 2 + b \ge 1$），[`GenusSurfaceField`](../topodraw/geometry.py#L1162-L1735) 与 [`build_genus_surface_mesh`](../topodraw/geometry.py#L1812-L2068) 构建 $C^2$ 光滑的水密三角网格：
- **拓扑布局**：$g = 0, b \ge 3$ 为带径向对称袖口的中心球体/裤子；$1 \le g \le 4$ 采用经典 Farb–Margalit / Hatcher 水平环柄链；$g \ge 5$ 自动排布为紧凑的二维六角/矩形环柄阵列；所有开放边界用 `CuffSpec` 建模为带喇叭张口的管状袖口。
- **平滑 SDF 融合**：利用立方平滑最小值 `_smin_cubic` 融合多个环面环柄与边界管，提供解析梯度 `grad()`、外法向 `normal()`、表面牛顿投影 `project(p, steps=3)` 与局部几何环境光遮蔽 `ao_at(p)`。
- **加速等值面提取（Block-Culled Dual Surface Nets）**：
  1. 自适应选择体素步长，并对 $z$ 网格相位做防切线微调，避免网格切片恰巧擦过环柄顶部产生退化尖点。
  2. 先以 $4 \times 4 \times 4$ 粗块检测中心点 $|f(c)| > \text{half\_diag}$，跳过绝大部分空白体素。
  3. 对每个符号变化的体素，求 12 条棱上所有零交点的均值并用 `project()` 精确拉回 $f(p)=0$ 等值面，生成单个对偶顶点。
  4. 遍历所有变号网格棱，连接共享该棱的 4 个体素对偶顶点生成一致外法向的四边形并拆为两个三角形。
  5. 对每个开放边界袖口调用 `_clip_mesh_plane()` 在精确法平面处裁剪开口并提取有序闭边界环 `boundary_loops` / `cuff_loops`。
- **循环覆叠曲面**：[`SymmetricGenusSurfaceField`](../topodraw/geometry.py#L2309-L2568) 用相同机制生成具有精确 $n$ 重旋转对称性的覆叠曲面 $\Sigma_{1 + n(g-1)}$。

#### ② 参数化流形与不可定向浸入模型
[`_build_parametric_grid_mesh`](../topodraw/geometry.py#L3342-L3415) 及系列函数构建球面、环面、圆盘、环带、Möbius 带、**Figure-8 Klein 瓶**、**经典玻璃瓶 Klein 瓶**（三次 Hermite 扫掠管）、**Lawson Klein 瓶**、**Boy 曲面**（Bryant–Kusner 复有理参数化）、**Cross-cap** 与 **Roman 曲面**。所有浸入网格同时保存二维图卡参数坐标 `chart_coords`、`chart_topology`（如 `"klein_u"`、`"rp2_disk"`）以及稀疏的等参曲率引导线 `guide_curves`。

#### ③ 曲面曲线合成与测地线缩短松弛
- 在高亏格曲面 `GenusSurfaceField` 上，`synthesize_curve_on_genus_surface()` 根据 IR 中的 `DehnThurstonCoord`（经线、纬线、腰线、袖口或经 Dehn 扭转后的缠绕曲线）构造初始空间闭环，再调用 `_relax_curve_on_field()` 执行切向弹性拉普拉斯平滑 + 步步 `project()` 回吸曲面，模拟曲率缩短流（geodesic relaxation）。
- 在环面晶格三角剖分上，`build_torus_triangulation_geometry()` 将有理坐标 `[i/m, j/n]` 映射到标准环面 $\mathbb{T}^2 \subset \mathbb{R}^3$，若开启 `relax_mode="geodesic"`，则调用 `_relax_geodesic_arc_on_torus()` 将每条三角剖分边松弛为光滑测地弧段。

#### ④ 通用机械计算几何求解器（[`topodraw/mesh_ops.py`](../topodraw/mesh_ops.py)）
TopoDraw 不对自交线和补空间脊图硬编码手工坐标，而是实现了适用于任意三角网格的通用求解器：
1. **精确 3D 网格自交与三重分支点提取（`extract_mesh_self_intersections`）**：
   - 将所有三角形放入 3D 空间哈希栅格，先做共享顶点与 AABB 重叠快速过滤。
   - **图卡拓扑感知内蕴距离过滤（`_intrinsic_chart_dist`）**：分别针对 `plane`、`torus`、`klein_u`、`klein_u_rev`、`rp2_disk`（含对径点边界穿越最短路）计算两个三角形质心的内蕴参数距离，低于阈值则判定为同一张曲面邻近片并跳过，避免误报。
   - **精确 Möller 三角形-三角形求交（`tri_tri_intersect_segment`）**：计算平面交线方向 $\mathbf{D} = \mathbf{n}_A \times \mathbf{n}_B$ 与两三角形截断区间重叠段。
   - **端点焊接、三重分支点聚类与平滑成链**：利用空间哈希 + 并查集将微小距离内的交线段端点焊接为无向图；对度 $\ge 3$ 的分支节点做 BFS 空间聚类坍缩，自动识别出具有 $\ge 4$ 条分支臂的**三重交点（Triple Points，如 Boy 曲面的 6 臂三重交点）**；沿图追踪开放链与闭合环，执行平滑并缝合微小数值缝隙。
2. **精确 3D 网格距离场与无碰撞中轴脊图松弛（`MeshDistanceField` + `relax_complement_spine`）**：
   - `closest_point_on_triangle()` 按 Voronoi 区域解析求解空间任意点 $p$ 到三角形 $(a,b,c)$ 的精确最近点。
   - `MeshDistanceField.nearest(p)` 基于 3D 空间桶执行带精确下界早停的逐层扩张立方壳搜索。
   - `relax_complement_spine()` 针对 $\mathbb{R}^3 \setminus M$ 补空间的初始种子脊图循环，交替施加弹性拉普拉斯平滑、距离场梯度 $+\nabla d_M$ 排斥力（防止靠近曲面）、可选中轴居中探测，以及硬性安全间隙屏障（`hard_min_clearance`），**数学上保证生成的补空间脊图与障碍曲面零穿透且曲率光滑**。

#### ⑤ 1D 纽结/链环圆管网格与 2D 平面图自动提取
- `build_knot_link_centerlines()` 合成素纽结（Catmull-Rom 闭样条）、环面纽结/链环（用 Bézout 系数分离多分量）、经典链环及复合纽结连通和的 3D 中心线。
- `build_closed_tube_mesh()` 沿中心线构造无扭转标架闭圆管三角网格，供立体着色模式渲染。
- `build_planar_diagram_2d()` 既支持解析模板，也能通过 `_extract_planar_diagram_from_3d()` 对 3D 曲线搜索最佳投影角自动检测所有 2D 上下交叉并生成平滑弧段 `PlanarCrossing2D`。

最后，`_choose_canonical_camera(ir, scene)` 为每种拓扑家族选定教科书级初始观测方位角与仰角 `(default_azimuth_deg, default_elevation_deg)`。

---

## 5. Stage 3：样式解析与多阶段 2.5D/3D 混合渲染管线

Stage 3 将无视觉信息的 `PanelScene` 与 `.style` 样式表结合，由 `render_ir_figure()`（[`topodraw/renderer.py`](../topodraw/renderer.py#L2668-L2829)）产出后端无关的矢量/光栅渲染树 `RenderedFigure`。

### 5.1 级联样式引擎（`style_engine.py` & `style.lark`）

1. **样式加载与预设继承（`StyleRegistry`）**：
   - 自动加载 [`topodraw/styles/`](../topodraw/styles) 中的 3 个内置预设：
     - `modern_shaded`（默认）：统一缎面浅蓝立体 Phong/AO 着色 + 深蓝轮廓线 + 一致多分量配色（蓝/红/绿）。
     - `immersion_xray`（`@preset immersion_xray extends modern_shaded`）：半透明磨砂玻璃壳体 + 内部自交线/脊图/背面虚线全透视。
     - `hatcher_bw`：100% 纯矢量黑白线稿 + 正交投影 + 隐藏虚线 + 交叉白边断口。
   - 若源码指定了 `stylesheet=...`，同步加载外部 `.style` 文件并递归解析 `@import "..."`。
   - 调用 `reg.resolve(preset_name)` 展开完整的 `@preset A extends B` 继承链，合并顶层覆盖规则生成 `StyleEngine`。
2. **类 CSS 选择器求值（`StyleEngine.query`）**：
   - 支持路径前缀匹配（如 `Surface.Shading`、`Submanifold.Curve`、`SpatialGraph.Edge`、`Silhouette`、`PlanarDiagram.Strand`、`Label`）、属性过滤（`[role=emphasis]`、`[tag=comp_2]`）与渲染伪状态（`:visible`、`:hidden`、`:under`）。
   - 所有命中规则按四元组优先级 `(len(path), len(attr_filters), len(pseudo_states), order)` 升序排序并逐属性覆盖，返回类型安全的 `ResolvedProps`（自动完成 `pt`/`mm`/`em` → `px` 单位换算、`#RGB`/`#RRGGBB` 颜色解析与 `vec3(...)` 光照向量归一化）。

### 5.2 多面板布局与交换图箭头

`render_ir_figure()` 根据 `IRFigure.layout`（如 `1x2`、`1x4`、`2x1`）、`show_frames` 和 `arrows` 计算整体画布尺寸与每个面板矩形 `(px, py, pw, ph)`：
- 对于带 `\Arrow` 的垂直交换图（如 5 叶循环覆叠 $p: \Sigma_{11} \to \Sigma_3$），通过 `_estimate_scene_aspect()` 预估每个面板投影纵横比，自适应分配行高。
- 支持为每个面板单独指定 `panel.style_preset`，也可由 CLI `--style` 统一覆盖。
- 面板渲染完成后，自动在源面板与目标面板边界之间合成水平、垂直或斜向的 `DrawArrow` 及其标签。

### 5.3 3D 面板渲染管线（`_render_3d_panel`）

这是从三维几何变成出版级二维插图的核心引擎，按严格顺序执行 6 个阶段：

```mermaid
flowchart LR
    S1["1. 样式驱动纽结形态\n立体圆管 vs 1D 线条"] --> S2["2. 相机优化与视口适配\n_optimize_camera_angles\nCamera3D.fit_viewport"]
    S2 --> S3["3. 构建 HLR 遮挡缓冲\n44x44 网格 OcclusionBuffer"]
    S3 --> S4["4. Layer 1 软光栅着色\nZ-Buffer Phong/AO + X-Ray 玻璃\n-> 内存 RGBA PNG"]
    S3 --> S5["5. Layer 1.5 - 4 矢量提取\n轮廓线 / 边界 / 5步二分 HLR\n3D 交叉白边断口 / 顶点"]
    S5 --> S6["6. Layer 5 智能标签避让\n_pick_label_position\n按 z_order 排序输出"]
```

#### ① 纽结/链环的样式自适应渲染
对于 `scene.knot_tubes` 中的每一条 1D 纽结/链环，查询 `Surface.Shading` 的 `model`：
- 若为非 `flat`（如 `modern_shaded` / `immersion_xray`），将 3D 圆管网格 `kt.tube_mesh` 送入立体着色管线；
- 若为 `flat`（如 `hatcher_bw`），自动退化为中心线 1D 空间曲线 `SpatialGraph.Edge`，交由后续交叉白边断口算法画出经典的黑白纽结图！

#### ② 相机视角能量优化与视口映射
- 结合 `Camera.elevation_bias` 与拓扑规范角度；若场景包含浸入曲面，调用 `_optimize_camera_angles()` 在 $5 \times 3$ 候选角度网格上最大化 `SelfIntersection` 与 `Focus` 曲线的投影开阔度 $\sqrt{\Delta x \cdot \Delta y}$ 及前景深度，防止自交曲线因退化视角压扁成直线。
- 构建 `Camera3D`（支持 `orthographic` 与 `perspective`），将所有三维顶点、曲线点、特征点投影并调用 `fit_viewport()` 自动适配面板矩形与留白。

#### ③ 精确屏幕空间 HLR 遮挡缓冲（`OcclusionBuffer`）
- 建立 $44 \times 44$ 均匀 2D 网格，将所有投影后的曲面三角形注册入所覆盖的网格桶。
- 任意查询点 $(s_x, s_y, z)$ 只需遍历其所在单个桶内的三角形，通过重心坐标 $(w_0, w_1, w_2)$ 精确插值表面深度 $z_{\text{surf}}$，判定是否存在 $z_{\text{surf}} > z + \text{bias}$ 的遮挡面。
- 支持 `exclude_meshes`：当某些壳体标记为 `role=shell` 或 `occlusion: transparent` 时，它们不遮挡内部对象，但附着在该透明壳上的曲线仍可相对自身宿主壳正确分出正面实线与背面虚线。

#### ④ Layer 1：零依赖纯 Python 软光栅平滑着色器（`_rasterize_shaded_meshes`）
当存在 `model != "flat"` 且 `opacity > 0.01` 的网格时（若为 `hatcher_bw` 全 `flat` 风格则完全跳过，产出 100% 纯矢量图）：
- 按超采样倍率创建像素缓冲（普通曲面 `1.35x`，浸入曲面 `1.75x`）。
- **Pass 1（不透明曲面，精确 Z-Buffer）**：对每个正面三角形逐像素重心插值相机空间法向 $\mathbf{N}$ 与环境光遮蔽值 $\text{AO}$，交由 `_shade_pixel()` 着色：
  - 包裹半球漫反射：$\text{diff} = \mathrm{clamp}(0.52 + 0.58\,(\mathbf{N}\cdot\mathbf{L}), 0, 1)$
  - 结合 AO 与菲涅尔边缘压暗（Rim Darkening）：$\text{tone} = \text{diff} \cdot (1 - k_{\text{ao}}\cdot \text{AO}) \cdot (1 - k_{\text{rim}}(1 - \mathbf{N}\cdot\mathbf{V})^{1.8})$
  - 三段平滑色调插值：`shadow_color` → `base_color` → `highlight_color`
  - Blinn–Phong 高光：叠加 $I_s (\mathbf{N}\cdot\mathbf{H})^{p} (1 - k_{\text{ao}}\cdot \text{AO})$
  - 若存在 `\Faces` 三角面着色请求（`face_patches`），按奇偶面组施加轻微冷蓝棋盘格微调。
- **Pass 2（半透明 X-Ray 玻璃，从后到前 Painter 合成）**：
  - 将所有半透明三角形按平均深度从远到近排序；跳过位于不透明 Z-Buffer 后方的像素；
  - 依据视角夹角计算菲涅尔玻璃透明度 $\alpha_{\text{src}} = \mathrm{clamp}(\alpha_{\text{base}}\cdot(0.48 + 0.72(1 - |\mathbf{N}\cdot\mathbf{V}|)^{1.2}), 0.08, 0.78)$（正视通透、轮廓边缘浓厚）；
  - 使用 Porter-Duff `source-over` 公式与已有 RGBA 缓冲混合。
- 最后用标准库 `zlib` + `struct` 实现的 `encode_rgba_png()` 直接编码为内存 PNG 字节流，封装为 `DrawRasterLayer`。

#### ⑤ Layer 1.5 – Layer 4：精准矢量提取、HLR 消隐与交叉白边断口
所有矢量图元按照严格的 `z_order` 画家层次叠加在着色层之上：

| 层次 (`z_order`) | 图元类型 | 核心算法与特性 |
| :---: | :--- | :--- |
| `5.0` | 矢量平面填充盘 | 仅在 `flat` 样式下绘制灰度子午盘多边形 |
| `6.0` / `8.0` | 浸入曲面等参引导线 | `Surface.Guide:hidden` / `:visible`，经 HLR 切分 |
| `10.0` | 被遮挡的曲面曲线 / 脊图 / 边界 | `_split_polyline_by_visibility()` 输出的 `:hidden` 虚线片段 |
| `10.2`–`10.3+` | 背景层交叉白边断口 | 前景线跨过背面虚线时，精准切在虚线层之上而不误伤前景线 |
| `11.0` / `12.0` | 隐藏轮廓线 / 隐藏开放边界 | 透视模式下（如 `immersion_xray`）可见的背面轮廓与袖口虚线 |
| `20.0` / `22.0` | 可见平滑轮廓线 / 可见开放边界 | **`_extract_smooth_silhouette_chains()`**：对每个顶点求 $g(p)=\mathbf{n}(p)\cdot\mathbf{v}(p)$，在三角面内部线性插值提取 $g=0$ 亚三角形零等值线，拼接成链并做 Taubin 式平滑（`_smooth_chain_3d`），再经 `OcclusionBuffer` 切分 |
| `25.0` / `28.0` / `30.0` | 可见子流形曲线 / 自交线 / 脊图 / 强调曲线 | **`_split_polyline_by_visibility()`**：评估 3 态可见性（`2=可见`, `1=自遮挡虚线`, `0=被其他不透明网格完全遮挡剔除`），在状态跳变边上做 **5 步二分查找**精确定位显隐分界点 |
| `35.0+` | **3D 交叉白边断口桥接** | **`_emit_crossing_white_gaps()`**：检测所有参与交叉的屏幕线段交点，按 3D 深度 $\Delta z$ 区分上下层（跳过同宿主切点），去重后按上方深度从后到前排序；用 `_extract_screen_arc()` 沿上方曲线截取弯曲的局部屏幕弧段，先绘制加宽白边（或浅蓝遮罩）切断下方线条，再重绘上方线条 |
| `50.0` | 前景顶点与三重交点 | `DrawCircle` 带白色外光晕；支持 `silhouette_clamp: keep_visible` 防止贴近轮廓线的三角剖分顶点被误隐藏 |

#### ⑥ Layer 5：智能标签避让排布（`_pick_label_position`）
为每条带 `label_latex` 的曲线、顶点与纽结分量自动挑选最清晰的标注位置：
- 对覆叠提升曲线（`cover_lift`）、外部标签（`outer_label`）或纽结分量优先选择径向最外侧并沿外径向偏移；
- 对常规曲线沿可见线段采样候选点，计算背离面板中心的外法向偏移，按“距已放置标签最小距离 + 外倾加分”打分，同时保证不越出面板边界。

### 5.4 三种专用 2D 面板渲染管线

当 `scene.mode` 为 2D 专用模式时，绕过 3D 相机与光栅器，直接生成 100% 纯矢量图元：
- **平面纽结/链环图（`_render_planar_diagram_panel`）**：等比适配视口，按连通分量查询 `PlanarDiagram.Strand[tag=comp_k]` 配色，对每个 `PlanarCrossing2D` 绘制沿上方弧段弯曲的白边断口与重绘上穿弧。
- **Artin 辫子与闭辫（`_render_braid_panel`）**：自顶向下逐行绘制生成元 $\sigma_i^{\pm 1}$ 编织交叉；若为 Alexander 闭辫，先求底层置换的循环分解使同一链环分量全程颜色一致，并在右侧绘制同心闭合回环。
- **基本多边形粘合图（`_render_fundamental_polygon_panel`）**：绘制正 $m$ 边形及内部着色，每条粘合边按 `sign` 在中点绘制 **1–4 个配对折线箭头（chevron）**（即使黑白稿也能无歧义辨认哪两条边粘合），若 `orientation_flip=True`（如 Klein 瓶 / $\mathbb{R}P^2$）自动叠加虚线风格。

---

## 6. Stage 4：多后端图像导出（SVG / TikZ / PDF / PNG）

后端无关的 `RenderedFigure` 最终由不同的导出器序列化为最终图像文件：

### 6.1 出版级 SVG 导出与原生 TeX 数学字形编译（`export_svg` + `tex_svg.py`）

[`export_svg()`](../topodraw/renderer.py#L3005-L3245) 与 [`topodraw/tex_svg.py`](../topodraw/tex_svg.py) 协作输出完全自包含的独立 SVG 文件：

1. **原生 TeX 数学公式矢量化（默认当系统 PATH 存在 `latex` 与 `dvisvgm` 时启用）**：
   - 收集整张图中所有面板标题、底部图注、曲线/顶点标注与箭头标签，构造去重后的 `(kind, latex_src)` 请求列表。
   - **双层缓存查询**：先查线程安全的进程内存字典 `_MEM_CACHE`，未命中再查操作系统临时目录下的持久化 JSON 缓存 `topodraw_tex_svg_cache_v1/<sha256>.json`。
   - **单次批处理编译**：将所有未命中项打包进同一份使用 `\usepackage[active,tightpage]{preview}` 的临时 `batch.tex`，一次运行 `latex -no-shell-escape` 生成 `batch.dvi`，再一次运行 `dvisvgm --no-fonts --exact-bbox --precision=2 --page=1-` 转成逐页 SVG 矢量路径。
   - **二分隔离容错（`_compile_with_bisect`）**：如果某条标签含非 ASCII/中文字符或非法 TeX 语法导致整批失败，自动二分缩小批次，只让出错的那一条退化为纯 Python `<tspan>`，不影响其余全部公式。
   - **全局 `<defs>` 字形去重**：解析 `dvisvgm` 输出时，对每个字形的 SVG `d` 路径做 SHA-1 哈希生成内容寻址 ID `tdg_<sha1>`，统一去重写入 SVG 顶层 `<defs>`，正文通过 `<use xlink:href="#tdg_..."/>` 复用；渲染标签时先绘制一层白色加粗描边光晕，再叠加前景色本体。
2. **纯 Python `<tspan>` 降级回退**：
   - 若无 TeX 工具链或显式设置 `use_tex=False` / 环境变量 `TOPODRAW_NO_TEX_SVG=1`，调用 `_latex_to_svg_tspans()` 将希腊字母、黑板粗体（`\mathbb`）、集合符号、上下标转换为标准 SVG `<text><tspan>` 渲染。
3. **SVG 层级装配**：
   - `<defs>`（样式与去重字形）→ 背景 `<rect>` → 每个面板 `<clipPath>` 裁剪组内依次写入：
     1. `<image href="data:image/png;base64,..."/>`（内联 Base64 着色光栅层）
     2. `<path .../>`（按 `z_order` 排好序的所有矢量轮廓、曲线、交叉断口）
     3. `<circle .../>`（带白色外环的前景顶点）
     4. 数学标注、面板标题与底部图注
   - 最顶层绘制跨面板箭头 `DrawArrow` 及其标签。

### 6.2 原生 LaTeX TikZ 导出（`export_tikz`）

[`export_tikz()`](../topodraw/renderer.py#L3258-L3406) 面向 LaTeX 论文原生排版（供 `topodraw.sty` 的 `mode=render` 和 PDF/PNG 导出使用）：
- **坐标变换**：以 `scale_cm = 1.0 / 34.0` 将 SVG 像素缩放为厘米单位，并将向下为正的屏幕 $y$ 轴翻转为向上为正的笛卡尔 $y$ 轴：`ty(y) = (H - y) * scale_cm`。
- **光栅层资产剥离**：将每个 `DrawRasterLayer.png_bytes` 写入 `asset_dir/<prefix>_<panel>_<idx>.png`，并在 TikZ 的 `scope` 裁剪区内以 `\node[inner sep=0pt] at (cx, cy) {\includegraphics[width=...cm,height=...cm]{...}};` 精确叠放在最底层。
- **矢量与原生字体保留**：所有 `DrawPolyline`、`DrawCircle`、`DrawArrow` 转为原生 TikZ `\path` / `\fill` / `\draw` 命令（自动换算 RGB 颜色、线宽 `pt` 与 `dash pattern`）；而所有数学标注和标题**直接保留原始 LaTeX 字符串**（如 `{$T_{\alpha}(\beta)$}`），由论文最终的 `pdflatex` 使用与正文完全一致的 TeX 数学字体排版。

### 6.3 PDF 与 PNG 图像生成（`cli.py`）

当用户请求 `--format pdf` 或 `--format png` 时（[`topodraw/cli.py`](../topodraw/cli.py#L63-L105)）：
1. 在临时目录中调用 `export_tikz()` 生成 TikZ 代码及关联着色 PNG 资产。
2. 用 `\documentclass[border=4pt]{standalone}` 包裹 TikZ 代码，调用 `pdflatex -interaction=nonstopmode -halt-on-error` 编译出边缘紧凑裁剪的矢量 **PDF**。
3. 若目标格式为 **PNG**，进一步调用 `pdftoppm -png -r <dpi> -singlefile figure.pdf <prefix>` 将矢量 PDF 光栅化为指定分辨率（默认 220 DPI）的最终 **PNG 图片**。

---

## 7. 端到端实战追踪：以 `case1_dehn_twist.tex` 为例

下面以真实示例 [`examples/case1_dehn_twist.tex`](../examples/case1_dehn_twist.tex) 为例，完整展示从 LaTeX 指令到最终图像每一步的实际产物。

### 第 1 步：用户书写的纯数学 LaTeX 指令

```latex
\begin{topofigure}[layout=1x2]
  \begin{topodraw}
    S &\coloneqq \Sigma_{2,1} \\
    \alpha &\coloneqq \Meridian(S, 1) \\
    \beta  &\coloneqq \Longitude(S, 1) \\
    \alpha_2 &\coloneqq \Meridian(S, 2) \\
    \delta &\coloneqq \Cuff(S, 1) \\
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

### 第 2 步：Parser 解析为 AST & 静态拓扑类型校验

- `parse_topodraw()` 忽略所有 `&` 与 `%` 注释，解析出 1 个 `TopofigureBlock(options={"layout": "1x2"})`，内含 1 个共享 `TopodrawBlock` 与 2 个 `PanelBlock`；同时确认所有 `[...]` 选项中无任何视觉属性泄露（通过 `E301` 检查）。
- `TypeChecker` 依次推导符号类型与不变量：
  - `S`：`OrientableSurface(dim=2, orientable=True, closed=False, genus=2, boundary_count=1, euler_char=-3)`
  - `\alpha`, `\beta`, `\alpha_2`, `\delta`：均为宿主在 `S` 上的 `TwoSidedCurve`（校验环柄号 `1, 2 <= g=2`，边界号 `1 <= b=1`，通过 `E206`）
  - `\Dehn_{\alpha}(\beta)`：校验 `\alpha` 是双侧简单闭曲线（通过 `E201`），且 `\alpha` 与 `\beta` 同宿于 `S`（通过 `E202`）
  - `\gamma`：标记测地松弛的 `TwoSidedCurve`

### 第 3 步：降级为 Zero-3D TIR v1.1 JSON（实测输出节选）

运行 `topodrawc emit-ir examples/case1_dehn_twist.tex`，得到完全不含 3D 坐标的组合拓扑 IR：

```json
{
  "ir_version": "1.1",
  "entities": {
    "surf_001": {
      "kind": "Surface",
      "invariants": { "dim": 2, "orientable": true, "genus_or_crosscaps": 2, "boundary_count": 1, "euler_char": -3 },
      "repr_format": "PantsDecompositionGraph",
      "repr_data": {
        "base_topology": "pants_assembly",
        "pants": [
          { "pant_id": 0, "cuffs": [1, 2, 3], "orientation": 1 },
          { "pant_id": 1, "cuffs": [4, 5, 6], "orientation": 1 },
          { "pant_id": 2, "cuffs": [7, 8, 9], "orientation": 1 }
        ],
        "seams": [
          { "seam_id": 1, "cuff_a": [0, 0], "cuff_b": [1, 0], "orientation_reversing": true, "twist_param": 0 },
          { "seam_id": 2, "cuff_a": [1, 1], "cuff_b": [2, 0], "orientation_reversing": true, "twist_param": 0 },
          { "seam_id": 3, "cuff_a": [0, 1], "cuff_b": [0, 2], "orientation_reversing": true, "twist_param": 0 },
          { "seam_id": 4, "cuff_a": [1, 2], "cuff_b": [2, 1], "orientation_reversing": true, "twist_param": 0 }
        ],
        "open_boundaries": [ { "boundary_index": 1, "pant_id": 2, "cuff_slot": 2 } ]
      }
    },
    "curve_003": {
      "kind": "CurveOnSurface", "host_surface": "surf_001", "curve_kind": "longitude",
      "dehn_thurston": [ { "seam_or_cuff_id": 1, "intersection_m": 1, "twist_t": 0 } ],
      "relax_flow": "none"
    },
    "curve_007": {
      "kind": "CurveOnSurface", "host_surface": "surf_001", "curve_kind": "canonical",
      "dehn_thurston": [ { "seam_or_cuff_id": 1, "intersection_m": 1, "twist_t": 1 } ],
      "relax_flow": "geodesic"
    }
  },
  "figures": [
    {
      "layout": "1x2",
      "style_preset": "modern_shaded",
      "panels": [ "...", "..." ]
    }
  ]
}
```

可以看到，原始纬线 $\beta$（`curve_003`）的 Dehn–Thurston 坐标是 `(m=1, t=0)`，施加右手 Dehn 扭转并测地松弛后得到的 $\gamma$（`curve_007`）变为 `(m=1, t=1, relax_flow="geodesic")`。

### 第 4 步：Stage 2 几何综合

对两个面板分别执行 `realize_panel_scene()`：
1. `surf_001`（$g=2, b=1$）构建 `GenusSurfaceField(2, 1)`：两个水平环柄 + 右侧一个喇叭形开放边界袖口，通过步长 `0.088` 的块裁剪 Dual Surface Nets 提取水密三角网格并做袖口平面裁剪，记录右侧开放边界 `boundary_loops` 与每个顶点的解析法向和 AO 值。
2. 左面板中，`\alpha`、`\alpha_2`、`\beta`、`\delta` 通过 `synthesize_curve_on_genus_surface()` 精确投影到 `GenusSurfaceField(2, 1)` 表面；右面板中，`\gamma` 根据 `(m=1, t=1)` 在环柄 1 附近绕过经线一圈并经 `_relax_curve_on_field()` 沿曲面松弛光滑。
3. `_choose_canonical_camera()` 为双曲曲面 $\Sigma_{2,1}$ 选定经典的 Farb–Margalit 俯视前视图角度 `(-10.0°, 56.0°)`。

### 第 5 步：Stage 3 样式解析与 3D 混合渲染

以默认样式 `modern_shaded` 为例：
1. `render_ir_figure()` 按 `1x2` 排版计算双面板矩形（总画布宽约 `854 px`、高约 `370 px`）。
2. 在每个面板内构建 `Camera3D`（透视投影，`elevation_bias` 融合后保持 `56°`）和 `44×44` `OcclusionBuffer`。
3. **Layer 1**：查询 `Surface.Shading[role=context]`（基色 `#C3DAF4`、高光 `#F7FBFF`、阴影 `#4D7CB8`、AO `0.46`），以 `1.35x` 超采样软光栅出平滑立体曲面，编码为内存 RGBA PNG。
4. **Layer 2**：提取 $g(p)=\mathbf{n}\cdot\mathbf{v}=0$ 亚三角形平滑轮廓线（`Silhouette[role=context]:visible` 深蓝 `1.70pt`）与右侧袖口边界（`Boundary:visible` `1.85pt`）。
5. **Layer 3**：对 $\alpha$、$\beta$、$\alpha_2$、$\delta$、$\gamma$ 做 5 步二分 HLR 切分；由于 `modern_shaded` 设置了 `Submanifold.Curve:hidden { visibility: hidden; }`，只保留清晰的正面实线（其中强调曲线 $\beta$ 与 $\gamma$ 匹配 `Submanifold.Curve[role=emphasis]:visible` 深靛蓝 `1.90pt`，辅助曲线匹配 `4pt, 2.2pt` 虚线）。
6. **Layer 5**：`_pick_label_position()` 自动为 $\alpha$、$\beta$、$\partial S$ 与 $T_\alpha(\beta)$ 找到不遮挡曲线且互不冲突的标注坐标。

### 第 6 步：Stage 4 导出为最终图像

- **输出为 TikZ**（如 [`examples/.topodraw-cache/demo_render_mode-fig1.tex`](../examples/.topodraw-cache/demo_render_mode-fig1.tex)）：
  ```latex
  \begin{tikzpicture}[x=1cm, y=1cm]
    \fill[color={rgb,255:red,255;green,255;blue,255}] (0,0) rectangle (25.1176,10.8824);
    \draw[rounded corners=3pt, ...] (0.2941,0.2941) rectangle (12.3529,10.5882);
    \begin{scope}
      \clip (0.2941,0.2941) rectangle (12.3529,10.5882);
      % Layer 1: 软光栅平滑着色 PNG 资产
      \node[inner sep=0pt] at (6.3235,5.1471)
        {\includegraphics[width=11.5882cm,height=9.1176cm]{.../demo_render_mode_fig1_0_0.png}};
      % Layer 2-3: 亚三角形轮廓线、边界与 HLR 切分后的曲线
      \path[draw={rgb,255:red,34;green,73;blue,125}, line width=1.70pt, ...] ...;
      \path[draw={rgb,255:red,14;green,40;blue,73}, line width=1.90pt, ...] ...;
      % Layer 5: 原生 LaTeX 数学标注与面板标题
      \node[..., font=\normalsize] at (3.7302,2.4957) {$\alpha$};
      \node[..., font=\normalsize] at (1.6514,5.2276) {$\beta$};
      \node[font=\footnotesize\bfseries, ...] at (6.3235,10.0588)
        {Canonical Curves $\alpha, \beta \subset \Sigma_{2,1}$};
    \end{scope}
    % ... 右侧 Panel 2 同理 ...
  \end{tikzpicture}
  ```
  再由 `pdflatex` 直接编入论文 PDF（或由 `standalone` + `pdftoppm` 转为独立 PDF / PNG 图片）。
- **输出为 SVG**：着色 PNG 直接以 `data:image/png;base64,...` 内联，所有曲线转为 `<path>`，而 `$\alpha$`、`$T_{\alpha}(\beta)$` 与标题通过 `tex_svg.py` 批量经 `latex + dvisvgm --no-fonts` 矢量化为不依赖任何外部字体的 Computer Modern `<path>` 字形，形成单文件可任意缩放的出版级 SVG 图像。

---

## 8. 核心模块与源码索引

| 阶段 | 文件路径 | 核心类 / 函数 | 职责摘要 |
| :--- | :--- | :--- | :--- |
| **Stage 0** | [`latex/topodraw.sty`](../latex/topodraw.sty) | `\topodraw@emitrendered`, `topodraw`, `topofigure`, `panel` | 双模式 LaTeX 宏包：公式排版 vs 缓存读取/`\write18` 调用 |
| **Stage 0 / 4** | [`topodraw/cli.py`](../topodraw/cli.py) | `main()`, `_cmd_render()`, `_cmd_precompile()`, `extract_topodraw_blocks()`, `_compile_tikz_to_pdf()`, `_compile_pdf_to_png()` | CLI 编译器 `topodrawc`、论文预编译与 PDF/PNG 外部驱动 |
| **Stage 0** | [`topodraw/server.py`](../topodraw/server.py) | `run_studio_server()` | 零依赖本地 Live Studio 实时编译预览服务 |
| **Stage 1.1** | [`topodraw/grammar/topodraw.lark`](../topodraw/grammar/topodraw.lark), [`topodraw/parser.py`](../topodraw/parser.py), [`topodraw/ast_nodes.py`](../topodraw/ast_nodes.py) | `parse_topodraw()`, `parse_style()`, `_TopoDrawTransformer`, `SymbolKey` | LALR(1) 解析、AST 构建、视觉泄露 `E301` 拦截 |
| **Stage 1.2** | [`topodraw/typesys.py`](../topodraw/typesys.py), [`topodraw/errors.py`](../topodraw/errors.py) | `TypeChecker`, `TypeRecord`, `analyze_polygon_word()`, `analyze_braid_word()`, `TopoDrawError` | 静态拓扑子类型系统、不变量推导与 `E100`–`E302` 诊断 |
| **Stage 1.3** | [`topodraw/ir.py`](../topodraw/ir.py), [`topodraw/lowering.py`](../topodraw/lowering.py) | `IRProgram`, `IRLowering`, `compile_source()`, `_build_sigma_pants()`, `_build_torus_lattice()` | Zero-3D TIR 数据模型与 AST → TIR 降级引擎 |
| **Stage 2** | [`topodraw/geometry.py`](../topodraw/geometry.py) | `realize_panel_scene()`, `GenusSurfaceField`, `build_genus_surface_mesh()`, `SymmetricGenusSurfaceField`, `build_closed_tube_mesh()`, `_choose_canonical_camera()` | TIR → 3D/2D 几何综合、SDF Dual Surface Nets、曲线松弛与规范视角 |
| **Stage 2** | [`topodraw/mesh_ops.py`](../topodraw/mesh_ops.py) | `extract_mesh_self_intersections()`, `tri_tri_intersect_segment()`, `MeshDistanceField`, `relax_complement_spine()` | 通用网格 Möller 自交/三重分支点提取、距离场与无碰撞中轴脊图松弛 |
| **Stage 3.1** | [`topodraw/grammar/style.lark`](../topodraw/grammar/style.lark), [`topodraw/style_engine.py`](../topodraw/style_engine.py), [`topodraw/styles/`](../topodraw/styles) | `StyleRegistry`, `StyleEngine`, `ResolvedProps` | 独立 `.style` 样式解析、预设继承与类 CSS 级联优先级求值 |
| **Stage 3.2–4** | [`topodraw/renderer.py`](../topodraw/renderer.py) | `render_ir_figure()`, `Camera3D`, `OcclusionBuffer`, `_rasterize_shaded_meshes()`, `_extract_smooth_silhouette_chains()`, `_split_polyline_by_visibility()`, `_emit_crossing_white_gaps()`, `export_svg()`, `export_tikz()` | 多面板排版、软光栅着色、HLR 消隐、交叉白边断口、SVG/TikZ 导出 |
| **Stage 4** | [`topodraw/tex_svg.py`](../topodraw/tex_svg.py) | `compile_latex_snippets()`, `_compile_with_bisect()`, `CompiledTexGlyphs` | 批量 `latex` + `dvisvgm` 数学字形矢量化、双层缓存与 `<defs>` 全局去重 |
