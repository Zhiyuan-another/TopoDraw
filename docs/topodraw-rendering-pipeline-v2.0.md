# TopoDraw v2.0 绘图管线全流程技术文档：从一条 LaTeX 拓扑指令到一张出版级图片

本文档系统阐述 **TopoDraw v2.0 (Route A)** 的端到端编译与渲染管线，完整拆解用户书写的纯数学 LaTeX 拓扑指令（含 `\begin{topodraw}`、`\begin{construct}`、`\begin{assemble}`、`\begin{topofigure}`，全程零三维坐标、零颜色、零线宽、零相机参数）是如何经过 **Stage 0 宏包/CLI 入口 → Stage 1 前端与 Zero-3D TIR v2.0 → Stage 2 六大正交通用几何引擎 → Stage 3 级联样式与 2.5D/3D 混合渲染 → Stage 4 多后端矢量/光栅导出**，最终生成出版级 **SVG / TikZ / PDF / PNG** 图像的。

---

## 1. 核心架构理念与端到端总览

相较于 v1.1 依赖少量定理宏与案例模板的设计，**TopoDraw v2.0** 彻底去除了全部案例特判模板、纽结/环链目录表与手工相机预设，建立在四大工程支柱之上：

1. **Valid-LaTeX-is-Valid-Topo 双模式哲学**  
   同一份 `.tex` 源码在 `\usepackage[mode=source]{topodraw}` 下直接排版为标准 LaTeX 数学公式与构造定义；在 `\usepackage[mode=render]{topodraw}` 或 `topodrawc` 下编译为出版级拓扑插图。
2. **语义与样式彻底解耦**  
   `.tex` 源码只描述流形、图、约束、胞腔骨架及抽象语义角色（`role` / `tag`）；视觉样式由 3 套内置全局预设（`modern_shaded`、`immersion_xray`、`hatcher_bw`）及可选 `.style` 覆写独立控制，前端通过 `E301` 拦截任何视觉泄露。
3. **Zero-3D 拓扑中间表示（TIR v2.0）**  
   前后端以完全不含 $(x, y, z)$ 坐标的 **TIR v2.0** 为契约边界，覆盖裤子分解图、半边网格、环面商格矩阵、多重图 `HandleGraphSpec`、空间约束装配 `IRConstraintAssembly`、胞腔复形 `IRCellComplex`、骨架视图 `IRSkeletonView`、Dehn–Thurston 坐标、Artin 辫词与 PD 交叉码。
4. **六大正交可泛化几何引擎（Zero Templates & Zero Catalogs）**  
   所有三维场景由 6 个通用数学与物理引擎协同求解，未见构型（如 Case 8 的三组全新约束图与 Case 12 的 12 块大型积木珊瑚）无需修改任何一行编译器代码即可直接编译渲染。

### 端到端数据流全景图

```mermaid
flowchart TD
    SRC["LaTeX 拓扑源码 (.tex)\ntopodraw / construct / assemble / topofigure"]

    subgraph ENTRY["Stage 0: 入口触发与源码提取"]
        E1["topodraw.sty (mode=render)\n读取缓存或触发 write18"]
        E2["topodrawc precompile\n递归展开 input 并批量预编译"]
        E3["topodrawc render / Python API\n单图编译导出 SVG / TikZ / PDF / PNG"]
        E4["topodrawc serve (Live Studio)\nHTTP /api/render + /api/formula 实时双览"]
    end

    subgraph FRONT["Stage 1: 编译器前端 (compile_source)"]
        P["1.1 词法/语法分析 (parser.py & topodraw.lark)\nLark LALR(1) + 上下文词法器\n检查 E100-E103 & E301-E302"]
        AST["强类型 AST (ast_nodes.py)\nTopodraw / Construct / Assemble / Topofigure"]
        TC["1.2 静态类型、约束与胞腔校验\n(typesys.py & cell_analysis.py)\nDAG包含 / 矛盾检测 / w1=0 定向校验\n检查 E104, E200-E232"]
        LW["1.3 组合式 TIR 降级 (lowering.py & ir.py)"]
        IR["IRProgram (TIR v2.0 JSON)\nZero-3D 组合不变量与约束/胞腔图"]
    end

    subgraph GEOM["Stage 2: 六大正交通用几何引擎 (PanelScene)"]
        DISP["realize_panel_scene() (geometry.py)\n场景模式自动分流"]
        ENG1["引擎 1: 解析曲面 / C2 SDF 环柄曲面\n与 Dehn 扭转测地松弛 (geometry.py)"]
        ENG2["引擎 2: 通用图增厚曲面 & 覆叠图\n3D布局 + SDF Dual Surface Nets (graph_surface.py)"]
        ENG3["引擎 3: 连续空间-拓扑约束求解器\n能量极小化 / 捏尖气球 / 避障弧 / Gauss环绕\n(constraint_solver.py)"]
        ENG4["引擎 4: 类 CW 胞腔积木拼装引擎\n缝合乐高 / 自粘合 / 双顶球 / 多面体混合求解\n(cell_solver.py)"]
        ENG5["引擎 5: 零目录 3D 闭辫 / 环面结 / 连通和\n+ 通用 Moller 三角形自交提取 (geometry.py & mesh_ops.py)"]
        ENG6["引擎 6: 纯几何驱动自动相机优化器\n_optimize_camera_from_geometry()"]
        G2D["2D 专用几何综合\nPlanarDiagram2D / BraidDiagram2D / FundamentalPolygon2D"]
        SCENE["PanelScene (scene_types.py)\nmeshes / curves / points / knot_tubes / 2D对象"]
    end

    STYLE["内置全局样式预设 (topodraw/styles/)\nmodern_shaded / immersion_xray / hatcher_bw\n+ 可选自定义 .style"]
    SENG["StyleRegistry -> StyleEngine\n级联选择器与优先级合并"]

    subgraph REND["Stage 3: 混合 2.5D/3D 渲染管线 (renderer.py)"]
        LAY["多面板布局 & 面板间箭头\nrender_ir_figure()"]
        OCC["44x44 屏幕空间 HLR 遮挡缓冲\nOcclusionBuffer"]
        RAST["Layer 1: 纯 Python 软光栅着色\nZ-Buffer Phong/AO + X-Ray 菲涅尔玻璃 -> RGBA PNG"]
        HLR["Layer 2-5: 矢量提取、消隐与标注\n亚三角形平滑轮廓 / 5步二分 HLR\n3D 交叉白边断口 / 智能避让标签"]
        R2D["2D 专用面板渲染器\n平面图 / Artin 辫 / 基本多边形"]
        RFIG["后端无关渲染树 (RenderedFigure)"]
    end

    subgraph OUT["Stage 4: 多后端导出与工作台"]
        SVG["export_svg() + tex_svg.py\nlatex + dvisvgm 批量矢量字形 + Base64 PNG"]
        TIKZ["export_tikz()\n原生 TikZ 矢量 + 外部着色 PNG + 原生 LaTeX 节点"]
        PDF["pdflatex (standalone / demo_render_mode.pdf)\n紧凑裁剪矢量 PDF 与整本论文 PDF"]
        PNG["pdftoppm (-png -r dpi)\n高分辨率光栅 PNG"]
    end

    SRC --> E1 & E2 & E3 & E4
    E1 & E2 & E3 & E4 --> P
    P --> AST --> TC --> LW --> IR
    IR --> DISP
    DISP --> ENG1 & ENG2 & ENG3 & ENG4 & ENG5
    ENG1 & ENG2 & ENG3 & ENG4 & ENG5 --> ENG6 --> SCENE
    DISP --> G2D --> SCENE
    STYLE --> SENG
    SCENE --> LAY
    SENG --> LAY
    LAY --> OCC
    OCC --> RAST & HLR
    LAY --> R2D
    RAST & HLR & R2D --> RFIG
    RFIG --> SVG
    RFIG --> TIKZ
    TIKZ --> PDF --> PNG
```

---

## 2. Stage 0：LaTeX 指令如何进入编译管线（4 条入口路径）

TopoDraw v2.0 的 4 条入口均统一汇入 `compile_source()` 与 `render_ir_figure()`。

### 2.1 路径 A：LaTeX 论文原生宏包 `topodraw.sty`（双模式编译）

位于 [`latex/topodraw.sty`](../latex/topodraw.sty)，支持 `topodraw`、`construct`、`assemble`、`topofigure` 与 `panel` 全部 5 类环境：

- **公式源码模式 `\usepackage[mode=source]{topodraw}`**：
  - 将全部基础算子、图增厚算子、11 个空间约束谓词与 20 余个胞腔积木宏注册为标准数学算子（其中 `\Dehn` 原生排版为 $T$，方括号选项经 `\topodraw@optbadge` 安全 `\detokenize` 渲染）。
  - `topodraw`、`construct`（带 `Construct <name>:` 标题）、`assemble`（带 `Assemble <name>:` 标题）与 `panel` 均直接展开为 `aligned` 公式块，零 Python 依赖即可编译整篇论文（见 [`examples/demo_source_mode.tex`](../examples/demo_source_mode.tex)）。
- **图形渲染模式 `\usepackage[mode=render]{topodraw}`**：
  - 顶层 `topodraw` / `construct` / `assemble` / `topofigure` 均调用 `\topodraw@emitrendered`：
    1. 递增图片计数器 `topodraw@fig`，查找 `.topodraw-cache/\jobname-fig<N>.tex`；
    2. 缓存命中时直接 `\resizebox{\linewidth}{!}{\input{...}}` 原位插入 TikZ 矢量图；
    3. 缓存缺失且开启 `--shell-escape` 时，写出 `.src.tex` 并调用 `topodrawc render ... --format tikz` 即时生成；否则输出友好的缓存提示框。
- **推荐离线预编译工作流 `topodrawc precompile`**（[`topodraw/cli.py`](../topodraw/cli.py#L182)）：
  - `extract_topodraw_blocks()`（[`topodraw/cli.py`](../topodraw/cli.py#L34)）剥离 `%` 注释行并递归展开 `\input{...}`，按出现顺序抽取所有 `topofigure` / `topodraw` / `construct` / `assemble` 块，批量写入 `.topodraw-cache/<jobname>-fig{i}.tex` 与 `.topodraw-cache/assets/` 着色 PNG，使普通 `pdflatex` 无需 `--shell-escape` 即可编出完整图形版论文（见 [`examples/demo_render_mode.tex`](../examples/demo_render_mode.tex)）。

### 2.2 路径 B：命令行编译器 `topodrawc`

位于 [`topodraw/cli.py`](../topodraw/cli.py#L207)，提供 6 个子命令与 `--version`：

```bash
python -m topodraw.cli --version                                    # topodrawc 2.0.0
python -m topodraw.cli check examples/case12_grand_modular_assemblies.tex
python -m topodraw.cli emit-ir examples/case6_spatial_construct_retracts.tex -o case6.ir.json
python -m topodraw.cli check-style topodraw/styles/modern_shaded.style
python -m topodraw.cli render examples/case10_curved_and_3d_assemblies.tex -o out.svg --style immersion_xray
python -m topodraw.cli precompile examples/demo_render_mode.tex
```

### 2.3 路径 C：Live Studio 本地交互服务 `topodrawc serve`

位于 [`topodraw/server.py`](../topodraw/server.py#L2148-L2251)，启动零第三方依赖的 `ThreadingHTTPServer`，提供完整的双览交互编辑体验：
- 内置全部 12 个 v2.0 示例、单遍无偏移 LaTeX 语法高亮编辑器（同步支持 `construct`/`assemble` 全部宏）、3 套内置风格实时切换、SVG 下载与 TikZ 一键复制；
- `POST /api/render`：实时运行 `compile_source()` → `render_ir_figure()` → `export_svg()` + `export_tikz()`；
- `POST /api/formula`：调用 [`topodraw/tex_svg.py`](../topodraw/tex_svg.py#L550) 的 `compile_formula_preview()`，通过 `topodraw.sty [mode=source]` + `latex`/`xelatex` + `dvisvgm`（或回退 `pdflatex` + `pdftoppm`）实时编译右侧公式排版预览，并支持内存与磁盘内容哈希缓存。

### 2.4 路径 D：Python API 与可视化工作台构建器

- 顶层包 [`topodraw/__init__.py`](../topodraw/__init__.py) 导出 `compile_source`、`render_ir_figure`、`render_source_to_figure`、`render_source_to_svg`、`render_source_to_tikz`、`export_svg`、`export_tikz` 等一站式接口。
- [`tools/build_preview.py`](../tools/build_preview.py) 一键完成全部 12 个 v2.0 案例的前端编译、3 套全局预设 SVG 生成（48 张）、`mode=source` 独立 PNG 与总合集 `preview/demo_source_mode.pdf`、TikZ 预编译与整本 `preview/demo_render_mode.pdf` 生成、18 组真实静态错误诊断（`E101`–`E301`），以及交互工作台 [`preview/index.html`](../preview/index.html) 装配。

---

## 3. Stage 1：编译器前端（LaTeX 源码 → AST → 静态校验 → Zero-3D TIR v2.0）

入口为 [`compile_source()`](../topodraw/lowering.py#L1325)：

```python
ast = parse_topodraw(source)                   # 1.1 词法/语法分析 + E301 视觉泄露拦截
check_res = TypeChecker().check_program(ast)   # 1.2 静态类型、空间约束与胞腔复形校验
ir = lower_to_ir(ast, check_res)               # 1.3 组合式降级为 Zero-3D TIR v2.0
```

### 3.1 词法与语法分析（`parser.py` & `topodraw.lark`）

1. **裸反斜杠预检（[`_precheck_bare_backslash`](../topodraw/parser.py#L617)）**：剔除 `%` 注释后检测非法裸 `\`，立刻抛出 `E101`。
2. **Lark LALR(1) + 上下文词法器**：文法定义于 [`topodraw/grammar/topodraw.lark`](../topodraw/grammar/topodraw.lark)，支持 4 类顶层单元（`topodraw_block`、`construct_block`、`assemble_block`、`topofigure_block`）、3 类语句（`directive_stmt`、`constraint_stmt`、`binding_stmt`）以及多左值绑定 `lvalue_list`（如 `S_1, S_2 \coloneqq \mathbb{S}^2`）。
3. **严格 LaTeX 词法契约**：自动忽略空白、`&` 与 `%` 注释；未加括号的多字符上下标触发 `E102`，带撇号双上标 `\beta'^2` 触发 `E103`。
4. **视觉泄露防火墙（[`_check_visual_leakage`](../topodraw/parser.py#L135)）**：在所有块、面板、指令与算子选项中扫描 16 个禁止视觉键（`color`、`stroke`、`stroke_width`、`fill`、`opacity`、`shadow`、`shading`、`camera`、`camera_angle`、`light`、`light_dir`、`dash`、`dash_array`、`halo_color`、`halo_width`、`line_width`），命中立即抛出 `E301`。

### 3.2 静态类型系统、约束一致性与胞腔定向校验（`typesys.py` & `cell_analysis.py`）

[`TypeChecker`](../topodraw/typesys.py#L715) 与 [`analyze_cell_complex()`](../topodraw/cell_analysis.py#L385) 在零三维前提下执行五大核心静态分析：

1. **名义子类型格与常规拓扑不变量**：校验 Dehn 扭转双侧性（`E201`）、宿主一致性（`E202`）、闭不可定向曲面禁嵌入 $\mathbb{R}^3$（`E203`）、抽象流形禁取补空间（`E204`）、连通和维数与链环歧义（`E205`）、边界/把手索引（`E206`）、切粘与手术合法性（`E207`）、环面商格最小规模 $m,n \ge 3$（`E209`）、基本多边形流形性（`E208`，[`analyze_polygon_word`](../topodraw/typesys.py#L180)）、Artin 辫生成元越界（`E211`，[`analyze_braid_word`](../topodraw/typesys.py#L557)）与环面结互素性（`E212`）。
2. **多重图与覆叠图单值置换校验（`E214`）**：验证 `\Graph` 顶点与边规格、`\CoveringGraph[sheets=n, perm=...]` 置换必须为 $\{1,\dots,n\}$ 双射、`\Thickening(G)` 要求图连通（否则拒绝并报错），精确计算 $\beta_1 = |E| - |V| + 1$ 与 $\chi = 2|V| - 2|E|$。
3. **空间约束块静态分析（[`_check_construct_block`](../topodraw/typesys.py#L1185) & [`_check_constraint`](../topodraw/typesys.py#L1299)）**：
   - 验证全部 11 个谓词的操作数类型签名与作用域（`E222`）；
   - 在 `\Inside` 有向图上运行 DFS 环检测拦截循环包含（`E220`）；
   - 计算 `\Inside` 传递闭包并与 `\Outside` 求交拦截内外矛盾（`E221`）。
4. **类 CW 胞腔复形组合分析（[`_check_assemble_block`](../topodraw/typesys.py#L914) & [`analyze_cell_complex`](../topodraw/cell_analysis.py#L385)）**：
   - 支持免冗余顶点的 1-骨架花束绑定（`B \coloneqq \mathbb{S}^1 \vee \dots \vee \mathbb{S}^1`）与隐式锥尖 `\Cone(c)`；
   - 校验全部 16 类标准积木（`TILE_SPECS`，[`cell_analysis.py`](../topodraw/cell_analysis.py#L31)）的边界环首尾闭合性、无回溯与 3-胞腔壳闭合性（`E231`）；
   - 在面邻接图上沿共享边执行 BFS 符号传播校验第一 Stiefel–Whitney 类 $w_1 = 0$，编译期直接拦截克莱因瓶、莫比乌斯带与定向冲突闭环（`E230`）；
   - 验证单面至多隶属 2 个 3-胞腔、`\Ball` 边界欧拉示性数严格满足 $\chi = 2$（`E232`），并计算完整 $f$-向量 `(f_0, f_1, f_2, f_3)` 与 $\chi$。
5. **跨面板作用域隔离**：`topofigure` 内共享的 `topodraw` / `construct` / `assemble` 块向共享环境注册符号；每个 `panel` 拷贝共享环境独立校验，互不污染。

### 3.3 组合式 Zero-3D TIR v2.0 降级（`lowering.py` & `ir.py`）

[`IRLowering`](../topodraw/lowering.py#L323) 生成 `IRProgram(ir_version="2.0", entities, figures)`，核心实体涵盖：
- `IRSurface`（4 种零三维组合格式：`PantsDecompositionGraph`、`SignHalfEdgeMesh`、`LatticeQuotient`、`HandleGraph`）与 `IRCombinatorialGraph`（`HandleGraphSpec`）；
- `IRCurveOnSurface`（Dehn–Thurston 坐标、环面斜率、`edge_loop` 边索引列表与 `relax_flow`）；
- `IRTriangulation` / `IRSubSkeleton`（0/1/2-骨架切片）；
- `IRRealization` / `IRComplement3D` / `IRSpatialGraph` / `IRPlanarDiagram`；
- `IRBraid` / `IRKnotLink`（仅 4 类数学家族：`torus_knot`、`torus_link`、`braid_closure`、`composite_knot`，零硬编码目录）；
- `IRConstraintAssembly`（成员原语列表 + 11 类空间约束关系边）；
- `IRCellComplex`（统一外定向的 0/1/2/3-胞腔与 `is_interior` / `is_self_glued` / `invariants`）与 `IRSkeletonView`（`\Skeleton(K, k)`）。

---

## 4. Stage 2：六大正交通用几何引擎（TIR v2.0 → `PanelScene`）

Stage 2 由 [`realize_panel_scene()`](../topodraw/geometry.py#L2748) 统一调度，共享三维/二维数据结构位于零循环依赖模块 [`topodraw/scene_types.py`](../topodraw/scene_types.py)。

### 4.1 场景模式自动分流

| 面板模式 (`scene.mode`) | 触发条件 | 产出几何容器 |
| :--- | :--- | :--- |
| `"braid"` | 全部为 `IRBraid`（或源自辫子的 2D 图） | `scene.braids: List[BraidDiagram2D]` |
| `"planar_diagram"` | 全部为 `IRPlanarDiagram` | `scene.planar_diagrams: List[PlanarDiagram2D]` |
| `"fundamental_polygon"` | 全部为 `SignHalfEdgeMesh` 格式的 `IRSurface` | `scene.polygons: List[FundamentalPolygon2D]` |
| `"3d"` | 所有 3D 曲面、图曲面、约束装配、胞腔复形、纽结管道与自交轨迹 | `scene.meshes`, `scene.curves`, `scene.points`, `scene.face_patches`, `scene.knot_tubes` |

### 4.2 六大正交通用几何引擎详解

#### 引擎 1：解析曲面、$C^2$ SDF 高亏格环柄曲面与测地松弛（[`topodraw/geometry.py`](../topodraw/geometry.py)）
- **高亏格曲面 $\Sigma_{g,b}$**：[`GenusSurfaceField`](../topodraw/geometry.py#L482) 与 [`build_genus_surface_mesh()`](../topodraw/geometry.py#L1132) 用立方平滑最小值 `smin_cubic` 融合任意数量环柄与喇叭形开边界袖口，通过 $4\times 4\times 4$ 块裁剪 Dual Surface Nets 提取水密三角网格，并在精确袖口法平面裁剪开口以记录 `boundary_loops`。
- **曲面曲线与 Dehn 扭转**：按 `DehnThurstonCoord` 合成初始闭环并沿隐式场切向拉普拉斯松弛 + 步步牛顿投影回吸曲面；平直环面商格三角剖分则按 `LatticeQuotient` 周期矩阵在 $\mathbb{T}^2 \subset \mathbb{R}^3$ 上松弛为光滑测地网。
- **解析沉浸模型**：支持 Figure-8 / 经典玻璃瓶 / Lawson 克莱因瓶，以及 Bryant–Kusner Boy 曲面 / Cross-cap / Roman 曲面，保留二维图卡参数坐标供 Möller 自交求解器过滤邻近片。

#### 引擎 2：通用图增厚曲面与覆叠空间引擎（[`topodraw/graph_surface.py`](../topodraw/graph_surface.py)）
将**任意有限连通多重图** $G=(V,E)$ 转换为光滑可定向曲面 $\partial N(G) \cong \Sigma_g$（$g = |E|-|V|+1$）：
1. **3D 谱/应力图布局（`_layout_vertices_3d`）**：针对循环覆叠图、完全图（如 $K_4$ 正四面体）、超立方体（如 $Q_3$ 正立方体）、树与任意不规则 Schreier 覆叠图，通过图论最短路径矩阵 + 3D Kamada–Kawai 弹簧应力极小化自动展开无碰撞立体骨架。
2. **光顺胶囊与自环 SDF 融合（[`HandleGraphField`](../topodraw/graph_surface.py#L216)）**：每条非自环边建模为平滑胶囊（平行重边自动沿局部法向弧形分离），每个自环建模为外伸环形环柄；全部图元经 `smin_cubic` 融合并支持解析梯度与几何 AO。
3. **块裁剪 Dual Surface Nets 提取（[`build_handle_graph_surface_mesh`](../topodraw/graph_surface.py#L425)）**：直接产出外法向一致的水密网格。
4. **精确射线步进经圈提取（[`extract_edge_meridian_loops`](../topodraw/graph_surface.py#L581)）**：对 `\EdgeLoop[cut]` 或 `\EdgeLoop(S, i)` 指定的每条边，在其法平面上以圆周射线步进追踪 $f(p)=0$ 等值交线，获得贴合表面的闭合经圈。

#### 引擎 3：声明式空间-拓扑约束连续求解器（[`topodraw/constraint_solver.py`](../topodraw/constraint_solver.py)）
[`solve_constraint_assembly()`](../topodraw/constraint_solver.py#L497) 以两阶段纯物理/几何算法求解任意 `\begin{construct}` 装配：
- **Stage A（连续实体位姿优化与奇点自适应）**：
  - 按包含深度与相切图拓扑（链、环、完全图 $K_4$、星形共享切点）自动初始化三维球体与环面位姿（`_detect_graph_layout_init`）；
  - 通过带阻尼梯度下降极小化包含、分离、外切/内切势能，并执行精确切点投影对齐；
  - **自动捏尖气球自适应（Pinched Balloon Adaptation）**：当 $\ge 3$ 个互在外部的球面共享同一切点 $x_0$ 时（如 Case 7 的 $W$ 与 Case 8 的三分支花束），普通刚性球体在 $\mathbb{R}^3$ 中不可能两两仅交于单点；求解器自动检测切点度 $\ge 3$，沿向外射线将各球面光滑变形为水滴状捏尖气球（`build_pinched_balloon_mesh`），严格在 $x_0$ 单点汇合且彼此零穿透。
- **Stage B（耦合一维曲线、避障弧与经圆盘求解）**：
  - `\CoreIn` / `\Thread` 沿环面主/副坐标帧生成解析核心环与穿孔链结环；
  - `\Pin` + `\Link` 生成穿过基点 $x_0$ 并与目标环形成 Hopf 链结的花束环（`_build_pinned_linked_loop`），并调用离散 **Gauss 环绕积分** `gauss_linking_number()` 校验 $|\mathrm{lk}| = 1$；
  - `\Connect` + `\Outside` 通过带障碍排斥的弹性路径求解器 `_build_obstacle_avoiding_arc()` 生成绕过全部障碍球体的光滑 1-胞腔桥弧；
  - `\MeridianCut` 将 $k$ 个经圆盘按等角分布嵌入环面管腔内部。

#### 引擎 4：类 CW 胞腔积木拼装引擎（[`topodraw/cell_solver.py`](../topodraw/cell_solver.py)）
[`solve_cell_complex()`](../topodraw/cell_solver.py#L4057) 将零三维 `IRCellComplex`（及其 `\Skeleton(K, k)` 切片）按拓扑结构自动路由至 4 套统一求解子引擎，并保证所有 2-胞腔具备一致向外法向与水密缝合：
1. **缝合口曲面乐高引擎（`_solve_seam_module_complex`）**：覆盖任意由 `\Hub[genus=g]`、`\Plate`、`\Pants`、`\Tube`/`\Cylinder`、`\Arch`、`\Dome`、`\Cone`、`\FlatDisk`、`\Annulus`、`\WedgeCap`、`\Homotopy` 沿 $\mathbb{S}^1$、`\Loop` 或花束缝合口拼装而成的曲面与三维双室复形（支持多枢纽与多步 BFS 端口坐标传递、零交叉极坐标 $k$-瓣花束几何、同伦收缩配边、多孔板打孔与 3-胞腔透明外壳/内部隔面标记）。
2. **基本多边形自粘合 CW 曲面引擎（`_solve_self_glued_surface_complex`）**：将 1-四边形环面 `\Quad(a,b,a^{-1},b^{-1})`、单管自粘合环面 `\Tube(c, c^{-1})` 及可定向 $4g$-边形闭曲面光滑实现于 $\mathbb{R}^3$ 并同步保留其 1-骨架闭环。
3. **双顶点平行弧地球仪引擎（`_solve_two_vertex_globe`）**：处理 2-顶点 / $k$-经弧球面拼装（如南北两穹顶与经线橙瓣条带）。
4. **通用多面体与平面/曲面混合 0-1-2-3 复形求解器（`_layout_general_complex_3d`）**：结合结构化分层/棱柱/双锥初始化、连续三维应力+共面+体积优化，合成全部平面块（`\Tri`、`\Quad`、`\Face`、`\FlatDisk`、`\Annulus`）与曲面块（`\Dome`、`\Cone`、`\Strip` Coons 曲面、`\Saddle` 猴鞍）及 3-胞腔室（`\Ball`、`\Solid`）。

#### 引擎 5：零目录一维纽结/闭辫与通用 Möller 自交求解器（`geometry.py` & `mesh_ops.py`）
- **通用 3D Alexander 闭辫（[`_braid_closure_curves_3d`](../topodraw/geometry.py#L2231)）**：对任意 $n$-股 Artin 辫词 $\beta \in B_n$，直接在三维空间构造编织段 + 外部同心闭合回环，再执行**带最小间距排斥的弹性绳长松弛**，产出零自交的立体三维闭辫中心线与无扭转圆管网格（`build_closed_tube_mesh`）。
- **环面结/链与一维连通和（[`_build_composite_knot_3d`](../topodraw/geometry.py#L2389)）**：任意 $(p,q)$ 环面结/链直接参数化构造，连通和 $K_1 \# K_2$ 通过切开端点并做三次 Hermite 桥接平滑融合。
- **机械 Möller 三角形-三角形自交提取（[`topodraw/mesh_ops.py`](../topodraw/mesh_ops.py#L229)）**：
  - `extract_mesh_self_intersections()` 利用 3D 空间哈希 + 图卡拓扑感知内蕴距离过滤（`plane` / `torus` / `klein_u` / `rp2_disk`）+ Möller 精确求交 + 并查集端点焊接 + 分支聚类，对任意沉浸网格自动提取全部双点曲线与三重交点（如 Boy 曲面 6-臂三重点）。
  - 同时保留通用的 `MeshDistanceField` 与 `relax_complement_spine()` 精确距离场求解器。

#### 引擎 6：纯几何驱动的自动相机优化器（[`_optimize_camera_from_geometry`](../topodraw/geometry.py#L3158)）
v2.0 彻底移除基于案例或模板 ID 的相机查表，改由 `_optimize_camera_from_geometry(scene)` 纯粹依据三维场景几何特征在候选方位角/仰角网格上自动打分选出最佳视角：
- 评估 2D 投影包围盒有效面积与纵横比均衡性；
- 最大化特征锚点（曲线中点、顶点、子网格质心、纽结分量）在投影平面上的分离度，抑制前景/背景退化重叠；
- 对含自交线、`Focus` 对象与透明壳体的场景自动偏好清晰展示内部穿孔与交叉角度的斜俯视角。

---

## 5. Stage 3：样式解析与多阶段 2.5D/3D 混合渲染管线

Stage 3 由 [`render_ir_figure()`](../topodraw/renderer.py#L2676) 将 `PanelScene` 与样式规则合成为后端无关渲染树 `RenderedFigure`。

### 5.1 级联样式引擎（`style_engine.py` & `style.lark`）

1. `StyleRegistry` 自动加载 [`topodraw/styles/`](../topodraw/styles) 中的 3 个内置全局预设（`modern_shaded`、`immersion_xray`、`hatcher_bw`），并支持可选外部 `.style` 文件及 `@import` / `@preset A extends B` 继承展开。
2. `StyleEngine.query(path, role=..., tags=..., states=...)` 按四元组优先级 `(len(path), len(attr_filters), len(pseudo_states), order)` 合并匹配声明，返回完成单位换算与颜色/向量解析的 `ResolvedProps`。

### 5.2 多面板布局与交换图箭头

`render_ir_figure()` 根据 `IRFigure.layout`、`show_frames` 与 `arrows` 分配画布尺寸与面板矩形，并在关联面板间自动合成带标签的 `DrawArrow`（如 Case 7 的 $X \to Y \leftarrow Z \to W$ 无框同伦序列图）。

### 5.3 3D 面板渲染管线（[`_render_3d_panel`](../topodraw/renderer.py#L1432)）

按严格顺序执行 6 个阶段：

1. **样式自适应纽结形态**：在 `modern_shaded` / `immersion_xray` 下渲染立体圆管 `kt.tube_mesh`；在 `hatcher_bw`（`model: flat`）下自动退化为 1D 中心线曲线并启用交叉白边断口。
2. **相机投影与视口适配**：结合 `_optimize_camera_from_geometry` 结果与样式 `Camera.elevation_bias` 构建 `Camera3D`，调用 `fit_viewport()` 自动铺满面板。
3. **屏幕空间 HLR 遮挡缓冲（`OcclusionBuffer`）**：建立 $44 \times 44$ 屏幕栅格桶，基于三角形重心插值精确判定任意查询点 $(s_x, s_y, z)$ 的遮挡状态，并对 `role=shell` / `tag=solid_shell` / `tag=cell_interior` / `occlusion: transparent` 网格跳过对内部实体的不透明遮挡。
4. **Layer 1 零依赖纯 Python 软光栅着色（[`_rasterize_shaded_meshes`](../topodraw/renderer.py#L486)）**：
   - `hatcher_bw` 全 `flat` 模式直接跳过，输出 100% 纯矢量；
   - **Pass 1（不透明 Z-Buffer）**：1.35x–1.75x 超采样，包裹半球漫反射 + AO + 边缘压暗（Rim Darkening）+ Blinn–Phong 高光三段色调插值；
   - **Pass 2（半透明 X-Ray 玻璃与三维胞腔透视壳）**：从后到前 Painter 排序 + 菲涅尔视角透明度调制 + Porter–Duff `source-over` 合成；
   - 直接以标准库 `zlib` + `struct` 编码为内存 RGBA PNG (`DrawRasterLayer`)。
5. **Layer 1.5–4 矢量提取、5 步二分 HLR 与交叉白边断口**：
   - [`_extract_smooth_silhouette_chains()`](../topodraw/renderer.py#L722)：提取 $g(p) = \mathbf{n}(p)\cdot\mathbf{v}(p) = 0$ 亚三角形零等值轮廓线并平滑成链；
   - [`_split_polyline_by_visibility()`](../topodraw/renderer.py#L857)：按 3 态可见性切分所有曲线、边界与骨架边，在显隐跳变处执行 **5 步二分查找**精确定位交界点；
   - [`_emit_crossing_white_gaps()`](../topodraw/renderer.py#L1182)：检测所有 3D 屏幕交叉，沿上方弯曲弧段先绘白边遮罩再重绘上方前景线；
   - 顶层绘制带白色光晕的前景顶点与三重点（支持 `silhouette_clamp: keep_visible`）。
6. **Layer 5 智能标签避让（[`_pick_label_position`](../topodraw/renderer.py#L1359)）**：综合外倾方向与已放置标签最小间距打分，自动规避曲线与面板边界碰撞。

### 5.4 三种专用 2D 面板渲染管线

- **平面图面板（`_render_planar_diagram_panel`）**：按连通分量配色并在每个 2D 交叉处绘制弯曲白边断口。
- **Artin 辫面板（`_render_braid_panel`）**：自顶向下绘制编织交叉，按置换循环着色。
- **基本多边形面板（`_render_fundamental_polygon_panel`）**：绘制正 $m$ 边形及 1–4 折线箭头（chevron），`orientation_flip=True` 自动叠加虚线风格。

---

## 6. Stage 4：多后端图像导出与公式实时预览

### 6.1 出版级 SVG 导出与原生 TeX 字形矢量化（`export_svg` + `tex_svg.py`）

[`export_svg()`](../topodraw/renderer.py#L3013) 协作 [`compile_latex_snippets()`](../topodraw/tex_svg.py#L372) 输出完全自包含、不依赖系统字体的 SVG：
- 单次批处理调用 `latex -no-shell-escape` + `dvisvgm --no-fonts --exact-bbox --precision=2`，支持内存 + 磁盘内容哈希双层缓存与失败二分隔离回退（`_compile_with_bisect`）；
- 每个字形路径以 SHA-1 内容寻址 ID `tdg_<sha1>` 写入顶层 `<defs>` 全局去重复用，正文经 `<use>` 引用并叠加白色描边光晕；
- 着色层内联为 `data:image/png;base64,...`，无 TeX 工具链时自动回退至纯 Python `<tspan>` 渲染。

### 6.2 原生 LaTeX TikZ、PDF 与 PNG 导出

- [`export_tikz()`](../topodraw/renderer.py#L3266)：输出带 `% Generated automatically by TopoDraw v2.0 (Stage 2 + Stage 3 Vector Backend)` 头的原生 TikZ 代码，将着色 PNG 剥离写入 `asset_dir`，并**原样保留所有 LaTeX 数学标注与标题**交由论文 `pdflatex` 统一排版。
- [`_compile_tikz_to_pdf()`](../topodraw/cli.py#L69) 与 `_compile_pdf_to_png()`：经 `standalone` + `pdflatex` 产出紧凑裁剪矢量 PDF，再经 `pdftoppm` 生成高分辨率 PNG。
- `tools/build_preview.py` 中的 `build_render_mode_pdf()` 直接复用默认风格渲染结果批量预编译全部 12 个案例的 TikZ 缓存并调用 `pdflatex` 生成整本 [`preview/demo_render_mode.pdf`](../preview/demo_render_mode.pdf)。

---

## 7. 端到端实战追踪（v2.0 双案例）

### 案例 A：声明式空间约束 — [`examples/case6_spatial_construct_retracts.tex`](../examples/case6_spatial_construct_retracts.tex)

1. **输入源码**：用两个 `\begin{construct}` 块（`R_{\text{un}}` 与 `R_{\text{lk}}`）分别组合 `\mathbb{S}^2`、`\mathbb{T}^2`、`\mathbb{S}^1`、`\Point` 与 `\Tangent`、`\Inside`、`\Outside`、`\Pin`、`\Link`、`\CoreIn`、`\Thread`。
2. **Stage 1 前端校验与 TIR v2.0 输出**：
   - `TypeChecker` 验证所有包含关系无环（通过 `E220`）、内外无矛盾（通过 `E221`）、`\CoreIn`/`\Thread` 目标为环面（通过 `E222`），绑定两个 `Assembly` 符号。
   - `topodrawc emit-ir` 输出零三维 `IRConstraintAssembly`（节选）：
   ```json
   {
     "ir_version": "2.0",
     "entities": {
       "asm_002": {
         "kind": "ConstraintAssembly",
         "id": "asm_002",
         "name": "R_{\\text{lk}}",
         "members": [
           { "member_id": "asm_002_m0", "symbol": "S", "prim_kind": "sphere" },
           { "member_id": "asm_002_m1", "symbol": "T", "prim_kind": "torus" },
           { "member_id": "asm_002_m2", "symbol": "A", "prim_kind": "circle", "role": "emphasis", "label_latex": "$A$" },
           { "member_id": "asm_002_m3", "symbol": "B", "prim_kind": "circle", "role": "emphasis", "label_latex": "$B$" },
           { "member_id": "asm_002_m4", "symbol": "x_0", "prim_kind": "point", "label_latex": "$x_0$" }
         ],
         "constraints": [
           { "kind": "inside",  "args": ["asm_002_m1", "asm_002_m0"] },
           { "kind": "tangent", "args": ["asm_002_m1", "asm_002_m0", "asm_002_m4"] },
           { "kind": "core_in", "args": ["asm_002_m2", "asm_002_m1"] },
           { "kind": "inside",  "args": ["asm_002_m3", "asm_002_m0"] },
           { "kind": "outside", "args": ["asm_002_m3", "asm_002_m1"] },
           { "kind": "thread",  "args": ["asm_002_m3", "asm_002_m1"] }
         ]
       }
     }
   }
   ```
3. **Stage 2 约束求解与 Gauss 验证**：`solve_constraint_assembly()` 将实心环面 $T$ 精确内切于外球壳 $S$ 的点 $x_0$，沿 $T$ 核心生成蓝管 $A$、沿 $T$ 穿孔且位于 $T$ 外 $S$ 内生成红管 $B$；离散 Gauss 环绕数验证 $|\mathrm{lk}(A, B)| \approx 1$（左面板非环链 $|\mathrm{lk}(A, B)| \approx 0$ 且每条花束环与对应圆环 $|\mathrm{lk}| \approx 1$）。
4. **Stage 3–4 渲染与导出**：外球壳匹配 `Surface.Shading[tag=outer_shell]` 透明玻璃，内环面与纽结圆管以 Z-Buffer + 菲涅尔合成，输出双面板 SVG / TikZ / PDF。

### 案例 B：类 CW 胞腔积木拼装 — [`examples/case10_curved_and_3d_assemblies.tex`](../examples/case10_curved_and_3d_assemblies.tex)

1. **输入源码**：4 个 `\begin{assemble}` 块分别拼装 3-管环面 `T_{\text{ring}}`、裤子+拱柄+穹顶环面 `T_{\text{arch}}`、双裤子亏格 2 曲面 `S_{\text{pants}}` 与穹顶+圆锥+内隔盘双室三维胞腔 `K_{\text{ice}}`。
2. **Stage 1 组合与定向校验**：`analyze_cell_complex()` 对 `T_{\text{ring}}` 校验 3 个 `\Tube` 在 3 条缝合圆周 `c_1, c_2, c_3` 上反向相接（$w_1 = 0$ 通过 `E230`），推导 `invariants = {dim: 2, orientable: true, closed: true, f_vector: [0, 3, 3, 0], euler_char: 0}`；对 `K_{\text{ice}}` 校验上下两个 `\Ball` 的边界壳各自闭合且 $\chi = 2$（通过 `E231`/`E232`），并自动将共享隔盘 `F` 标记为 `is_interior = true`。
3. **Stage 2 缝合乐高求解**：`solve_cell_complex()` 通过 Seam-Port Curved Lego 引擎自动沿共享圆周缝合口对齐端口法向与半径，合成 $C^1$ 光滑连续的三维曲面网格；`K_{\text{ice}}` 外部穹顶与圆锥自动附加 `solid_shell` 标签，内部隔盘附加 `cell_interior` 标签。
4. **Stage 3–4 渲染与导出**：在 `modern_shaded`、`immersion_xray`、`hatcher_bw` 三种预设下零修改输出一致的 4 面板矢量插图，其中 `K_{\text{ice}}` 的透明三维胞腔壳清晰透视出内部灰色/蓝灰色隔盘。

---

## 8. 核心模块与源码索引

| 阶段 | 文件路径 | 规模 | 核心类 / 函数 | 职责摘要 |
| :--- | :--- | :---: | :--- | :--- |
| **Stage 0** | [`latex/topodraw.sty`](../latex/topodraw.sty) | 308 行 | `\topodraw@emitrendered`, `topodraw`, `construct`, `assemble`, `topofigure`, `panel` | 双模式 LaTeX 宏包：公式排版 vs 缓存读取/`\write18` 调用 |
| **Stage 0 / 4** | [`topodraw/cli.py`](../topodraw/cli.py) | 292 行 | `main()`, `_cmd_render()`, `_cmd_precompile()`, `extract_topodraw_blocks()`, `_compile_tikz_to_pdf()` | `topodrawc` CLI 编译器（`check`/`emit-ir`/`check-style`/`render`/`precompile`/`serve`/`--version`） |
| **Stage 0** | [`topodraw/server.py`](../topodraw/server.py) | 2251 行 | `create_studio_server()`, `run_studio_server()` | 零依赖本地 Live Studio（实时 SVG 出图 + `mode=source` 公式排版双览） |
| **Stage 1.1** | [`topodraw/grammar/topodraw.lark`](../topodraw/grammar/topodraw.lark), [`topodraw/parser.py`](../topodraw/parser.py), [`topodraw/ast_nodes.py`](../topodraw/ast_nodes.py) | 208 / 697 / 290 行 | `parse_topodraw()`, `parse_style()`, `_precheck_bare_backslash()`, `_check_visual_leakage()`, `SymbolKey` | LALR(1) 解析、多环境 AST 构建、视觉泄露 `E301` 拦截 |
| **Stage 1.2** | [`topodraw/typesys.py`](../topodraw/typesys.py), [`topodraw/cell_analysis.py`](../topodraw/cell_analysis.py), [`topodraw/errors.py`](../topodraw/errors.py) | 2461 / 864 / 35 行 | `TypeChecker`, `_check_construct_block()`, `_check_assemble_block()`, `analyze_cell_complex()`, `TILE_SPECS`, `TopoDrawError` | 静态拓扑子类型系统、空间约束一致性（`E220`–`E222`）与胞腔定向/3-室校验（`E230`–`E232`） |
| **Stage 1.3** | [`topodraw/ir.py`](../topodraw/ir.py), [`topodraw/lowering.py`](../topodraw/lowering.py) | 426 / 1331 行 | `IRProgram` (TIR v2.0), `IRConstraintAssembly`, `IRCellComplex`, `HandleGraphSpec`, `IRLowering`, `compile_source()` | Zero-3D TIR v2.0 数据模型与纯组合式 AST → TIR 降级引擎 |
| **Stage 2 (共享)** | [`topodraw/scene_types.py`](../topodraw/scene_types.py) | 598 行 | `PanelScene`, `SurfaceMesh`, `Curve3D`, `KnotTube3D`, `gauss_linking_number()`, `build_pinched_balloon_mesh()` | 零循环依赖 3D/2D 场景图元、向量工具与解析基础网格 |
| **Stage 2 (曲面/结/相机)** | [`topodraw/geometry.py`](../topodraw/geometry.py) | 3263 行 | `realize_panel_scene()`, `GenusSurfaceField`, `build_genus_surface_mesh()`, `_braid_closure_curves_3d()`, `_optimize_camera_from_geometry()` | 场景分流、SDF 环柄曲面、零目录 3D 闭辫/环面结/连通和与纯几何自动相机 |
| **Stage 2 (图曲面)** | [`topodraw/graph_surface.py`](../topodraw/graph_surface.py) | 633 行 | `HandleGraphField`, `build_handle_graph_surface_mesh()`, `extract_edge_meridian_loops()` | 任意有限多重图与覆叠图的 3D 布局、SDF 增厚曲面与法平面经圈提取 |
| **Stage 2 (约束求解)** | [`topodraw/constraint_solver.py`](../topodraw/constraint_solver.py) | 1258 行 | `solve_constraint_assembly()`, `_build_pinned_linked_loop()`, `_build_obstacle_avoiding_arc()` | 声明式 `\begin{construct}` 连续能量极小化、捏尖气球自适应、避障弧与 Gauss 链结验证 |
| **Stage 2 (胞腔积木)** | [`topodraw/cell_solver.py`](../topodraw/cell_solver.py) | 4088 行 | `solve_cell_complex()`, `_solve_seam_module_complex()`, `_solve_self_glued_surface_complex()`, `_layout_general_complex_3d()` | 类 CW `\begin{assemble}` 四合一三维实现引擎与 `\Skeleton(K, k)` 切片 |
| **Stage 2 (网格算子)** | [`topodraw/mesh_ops.py`](../topodraw/mesh_ops.py) | 820 行 | `extract_mesh_self_intersections()`, `MeshDistanceField`, `relax_complement_spine()` | 通用机械 Möller 三角形自交/三重交点提取与精确距离场求解器 |
| **Stage 3.1** | [`topodraw/grammar/style.lark`](../topodraw/grammar/style.lark), [`topodraw/style_engine.py`](../topodraw/style_engine.py), [`topodraw/styles/`](../topodraw/styles) | 67 / 301 / 1229 行 | `StyleRegistry`, `StyleEngine`, `ResolvedProps` | 独立 `.style` 样式解析、3 套全局内置预设与类 CSS 优先级求值 |
| **Stage 3.2–4** | [`topodraw/renderer.py`](../topodraw/renderer.py) | 3478 行 | `render_ir_figure()`, `_render_3d_panel()`, `_rasterize_shaded_meshes()`, `_extract_smooth_silhouette_chains()`, `_split_polyline_by_visibility()`, `_emit_crossing_white_gaps()`, `export_svg()`, `export_tikz()` | 多面板排版、软光栅 Phong/AO/X-Ray 着色、5 步二分 HLR、交叉白边断口与 SVG/TikZ 导出 |
| **Stage 4** | [`topodraw/tex_svg.py`](../topodraw/tex_svg.py) | 842 行 | `compile_latex_snippets()`, `compile_formula_preview()`, `CompiledTexGlyphs` | 批量 `latex` + `dvisvgm` 矢量数学字形编译与 Live Studio `mode=source` 公式预览 |
| **工具与测试** | [`tools/build_preview.py`](../tools/build_preview.py), [`tests/test_frontend.py`](../tests/test_frontend.py), [`tests/test_backend.py`](../tests/test_backend.py) | 3194 / 569 / 317 行 | `build_render_mode_pdf()`, `compile_payload()`, `TestBenchmarksV2`, `TestStaticDiagnosticsV2`, `TestGeneralEnginesAndRendererV2` | 全量 12 案例工作台与双模式 PDF 构建、48 项端到端与诊断回归测试 |
