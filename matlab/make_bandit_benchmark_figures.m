function make_bandit_benchmark_figures(paperOnly)
%MAKE_BANDIT_BENCHMARK_FIGURES Figures for the 30-seed standard benchmark.
% Every curve is read from verified scalar tables.  Lines connect observed
% cells only; there is no smoothing or fitted scaling exponent.
%
% make_bandit_benchmark_figures(true) reads only the inputs needed by the
% current paper.  The default false value retains the archived exploratory
% figure pipeline for internal use.

if nargin < 1
    paperOnly = false;
end

thisDir = fileparts(mfilename('fullpath'));
inputDir = fullfile(thisDir, 'inputs');
outputDir = fullfile(thisDir, 'figures');
if ~exist(outputDir, 'dir'); mkdir(outputDir); end

LK = readtable(fullfile(inputDir, 'large_k_corruption.csv'), 'TextType', 'string');
LKF = readtable(fullfile(inputDir, 'large_k_fixed_budget.csv'), 'TextType', 'string');
MF = readtable(fullfile(inputDir, 'main_figure_summary.csv'), 'TextType', 'string');
MFT = readtable(fullfile(inputDir, 'main_figure_trajectory.csv'), 'TextType', 'string');
MFC = readtable(fullfile(inputDir, 'main_figure_corruption.csv'), 'TextType', 'string');
USS = readtable(fullfile(inputDir, 'uss_main_summary.csv'), 'TextType', 'string');
USST = readtable(fullfile(inputDir, 'uss_main_trajectory.csv'), 'TextType', 'string');
USSS = readtable(fullfile(inputDir, 'uss_supplement_summary.csv'), 'TextType', 'string');
validate_paper_tables(LK, LKF, MF, MFT, MFC, USS, USST, USSS);
P = BwkPlot.palette();

make_large_k_corruption(MF, MFT, MFC, USS, USST, P, outputDir);
make_supp_attack_coverage(LK, USSS, P, outputDir);
make_large_k_fixed_budget(LKF, USSS, P, outputDir);

if paperOnly
    disp('Current paper performance figures generated.');
    return
end

S = readtable(fullfile(inputDir, 'bandit_benchmark_summary.csv'), 'TextType', 'string');
A = readtable(fullfile(inputDir, 'bandit_benchmark_attack_aggregate.csv'), 'TextType', 'string');
C = readtable(fullfile(inputDir, 'bandit_benchmark_paired_comparisons.csv'), 'TextType', 'string');
G = readtable(fullfile(inputDir, 'bandit_benchmark_trajectory.csv'), 'TextType', 'string');
PS = readtable(fullfile(inputDir, 'predictability_benchmark_summary.csv'), 'TextType', 'string');
PC = readtable(fullfile(inputDir, 'predictability_benchmark_comparisons.csv'), 'TextType', 'string');
PG = readtable(fullfile(inputDir, 'predictability_benchmark_trajectory.csv'), 'TextType', 'string');
R = readtable(fullfile(inputDir, 'rate_diagnostic_summary.csv'), 'TextType', 'string');
F = readtable(fullfile(inputDir, 'fixed_c_baseline_summary.csv'), 'TextType', 'string');
FC = readtable(fullfile(inputDir, 'fixed_c_baseline_paired.csv'), 'TextType', 'string');
LKT = readtable(fullfile(inputDir, 'large_k_trajectory.csv'), 'TextType', 'string');
LKP = readtable(fullfile(inputDir, 'large_k_corruption_paired.csv'), 'TextType', 'string');
NR = readtable(fullfile(inputDir, 'numerical_revision_summary.csv'), 'TextType', 'string');
NP = readtable(fullfile(inputDir, 'numerical_revision_paired.csv'), 'TextType', 'string');
validate_tables(S, A, C, G, PS, PC, PG, R, F, FC, LK, LKT, LKF, LKP, ...
    MF, MFT, MFC, USS, USST, USSS);

make_supp_mechanism_ablation(NR, NP, P, outputDir);
make_main(PS, PC, PG, R, P, outputDir);
make_rate_diagnostic(R, P, outputDir);
make_tail_and_attack_map(A, C, P, outputDir);
make_gap_sensitivity(A, P, outputDir);
make_fixed_c(F, P, outputDir);
make_fixed_c_cumulative_linear(F, P, outputDir);
disp('Bandit-standard benchmark figures generated.');
end


function validate_paper_tables(LK, LKF, MF, MFT, MFC, USS, USST, USSS)
assert(height(LK) == 99 && all(LK.n == 30));
assert(isequal(sort(unique(LK.K))', [8 12 16]));
assert(isequal(sort(unique(LK.M))', [10 14 18]));
assert(isequal(sort(unique(LK.corruption_rate))', (0:2:20)/100));
assert(all(abs(LK.minimum_vertex_gap-0.125) < 1e-12));
assert(all(LK.max_prefix_violation <= 1e-9));
assert(all(LK.regret_over_T_ci95_lower <= LK.regret_over_T_mean + 1e-12));
assert(all(LK.regret_over_T_ci95_upper >= LK.regret_over_T_mean - 1e-12));

assert(height(LKF) == 132 && all(LKF.n == 30));
assert(isequal(unique(LKF.K)', 16));
assert(isequal(sort(unique(LKF.requested_C))', [200 400 600 800]));
assert(numel(unique(LKF.T)) == 11 && all(LKF.max_prefix_violation <= 1e-9));
assert(all(LKF.pseudo_regret_ci95_lower <= LKF.pseudo_regret_mean + 1e-12));
assert(all(LKF.pseudo_regret_ci95_upper >= LKF.pseudo_regret_mean - 1e-12));

assert(height(MF) == 57 && all(MF.n == 30));
assert(height(MFT) == 183 && all(MFT.n == 30));
assert(height(MFC) == 33 && all(MFC.n == 30));
assert(isequal(sort(unique(MF(MF.suite == "fixed_budget", :).K))', ...
    [4 6 8 10 12 14 16]));
assert(all(abs(MF(MF.suite == "fixed_budget", :).requested_C - 400) < 1e-9));
assert(all(abs(MFT.corruption_rate - 0.04) < 1e-12) && ...
    all(MFT.K == 8) && all(MFT.T == 64000));
assert(isequal(sort(unique(MFC.corruption_rate))', (0:2:20)/100));
assert(all(MFC.K == 8) && all(MFC.T == 20000));

assert(height(USS) == 30 && all(USS.n == 30));
assert(height(USST) == 61 && all(USST.n == 30));
assert(all(USS.algorithm == "ucb_simplex_skip_known_cost"));
assert(all(USST.algorithm == "ucb_simplex_skip_known_cost"));
assert(all(USS.max_prefix_violation <= 1e-9));
assert(all(USS.pseudo_regret_ci95_lower <= USS.pseudo_regret_mean + 1e-12));
assert(all(USS.pseudo_regret_ci95_upper >= USS.pseudo_regret_mean - 1e-12));
assert(all(USST.cumulative_pseudo_regret_ci95_lower <= ...
    USST.cumulative_pseudo_regret_mean + 1e-12));
assert(all(USST.cumulative_pseudo_regret_ci95_upper >= ...
    USST.cumulative_pseudo_regret_mean - 1e-12));

assert(height(USSS) == 66 && all(USSS.n == 30));
assert(all(USSS.algorithm == "ucb_simplex_skip_known_cost"));
assert(all(USSS.max_prefix_violation <= 1e-9));
assert(all(USSS.pseudo_regret_ci95_lower <= ...
    USSS.pseudo_regret_mean + 1e-12));
assert(all(USSS.pseudo_regret_ci95_upper >= ...
    USSS.pseudo_regret_mean - 1e-12));
ussCoverage = USSS(USSS.suite == "corruption", :);
ussFixed = USSS(USSS.suite == "fixed_budget", :);
assert(height(ussCoverage) == 22 && isequal(sort(unique(ussCoverage.K))', [12 16]));
assert(all(groupcounts(ussCoverage.K) == 11));
assert(height(ussFixed) == 44 && all(ussFixed.K == 16));
assert(isequal(sort(unique(ussFixed.requested_C))', [200 400 600 800]));
assert(all(groupcounts(ussFixed.requested_C) == 11));
end


function validate_tables(S, A, C, G, PS, PC, PG, R, F, FC, LK, LKT, LKF, LKP, ...
    MF, MFT, MFC, USS, USST, USSS)
assert(height(S) == 405 && all(S.n == 30));
assert(height(A) == 174 && all(A.n == 30));
assert(height(C) == 270);
assert(height(G) == 180 && all(G.n == 30));
assert(all(S.max_prefix_violation <= 1e-9));
assert(numel(unique(S.algorithm)) == 3);
assert(numel(unique(G.algorithm)) == 3);
assert(isequal(sort(unique(A(A.suite == "corruption", :).corruption_rate))', (1:20)/100));
assert(all(A.regret_over_T_ci95_lower <= A.regret_over_T_mean + 1e-12));
assert(all(A.regret_over_T_ci95_upper >= A.regret_over_T_mean - 1e-12));
assert(all(A.surcharge_over_T_ci95_lower <= A.surcharge_over_T_mean + 1e-12));
assert(all(A.surcharge_over_T_ci95_upper >= A.surcharge_over_T_mean - 1e-12));
assert(height(PS) == 63 && all(PS.n == 30));
assert(height(PC) == 42 && all(PC.n == 30));
assert(height(PG) == 150 && all(PG.n == 30));
assert(isequal(sort(unique(PS.corruption_rate))', (0:20)/100));
assert(all(PS.max_prefix_violation <= 1e-9));
assert(all(PS.regret_over_T_ci95_lower <= PS.regret_over_T_mean + 1e-12));
assert(all(PS.regret_over_T_ci95_upper >= PS.regret_over_T_mean - 1e-12));
assert(height(R) == 64 && all(R.n == 30));
assert(numel(unique(R.T)) == 16 && ...
    isequal(sort(unique(R.requested_C))', [0 200 400 800]));
assert(all(R.max_prefix_violation <= 1e-9));
assert(all(R.regret_over_T_ci95_lower <= R.regret_over_T_mean + 1e-12));
assert(all(R.regret_over_T_ci95_upper >= R.regret_over_T_mean - 1e-12));
assert(height(F) == 240 && all(F.n == 30));
assert(height(FC) == 160 && all(FC.n == 30));
assert(isequal(sort(unique(F.requested_C))', [0 200 400 600 800]));
assert(numel(unique(F.T)) == 16 && numel(unique(F.algorithm)) == 3);
assert(all(F.max_prefix_violation <= 1e-9));
assert(all(F.pseudo_regret_ci95_lower <= F.pseudo_regret_mean + 1e-12));
assert(all(F.pseudo_regret_ci95_upper >= F.pseudo_regret_mean - 1e-12));
assert(height(LK) == 99 && all(LK.n == 30));
assert(isequal(sort(unique(LK.K))', [8 12 16]));
assert(isequal(sort(unique(LK.M))', [10 14 18]));
assert(isequal(sort(unique(LK.corruption_rate))', (0:2:20)/100));
assert(all(abs(LK.minimum_vertex_gap-0.125) < 1e-12));
assert(all(LK.max_prefix_violation <= 1e-9));
assert(all(LK.regret_over_T_ci95_lower <= LK.regret_over_T_mean + 1e-12));
assert(all(LK.regret_over_T_ci95_upper >= LK.regret_over_T_mean - 1e-12));
assert(height(LKT) == 183 && all(LKT.n == 30));
assert(isequal(unique(LKT.K)', 16) && all(abs(LKT.corruption_rate-0.12) < 1e-12));
assert(all(groupcounts(LKT.algorithm) == 61));
assert(all(LKT.cumulative_pseudo_regret_ci95_lower <= ...
    LKT.cumulative_pseudo_regret_mean + 1e-12));
assert(all(LKT.cumulative_pseudo_regret_ci95_upper >= ...
    LKT.cumulative_pseudo_regret_mean - 1e-12));
assert(height(LKF) == 132 && all(LKF.n == 30));
assert(isequal(unique(LKF.K)', 16));
assert(isequal(sort(unique(LKF.requested_C))', [200 400 600 800]));
assert(numel(unique(LKF.T)) == 11 && all(LKF.max_prefix_violation <= 1e-9));
assert(all(LKF.pseudo_regret_ci95_lower <= LKF.pseudo_regret_mean + 1e-12));
assert(all(LKF.pseudo_regret_ci95_upper >= LKF.pseudo_regret_mean - 1e-12));
assert(height(LKP) == 66 && all(LKP.n == 30));
assert(numel(unique(LKP.comparison)) == 2);
assert(all(LKP.regret_difference_ci95_lower <= LKP.regret_difference_mean + 1e-12));
assert(all(LKP.regret_difference_ci95_upper >= LKP.regret_difference_mean - 1e-12));
assert(height(MF) == 57 && all(MF.n == 30));
assert(height(MFT) == 183 && all(MFT.n == 30));
assert(height(MFC) == 33 && all(MFC.n == 30));
assert(isequal(sort(unique(MF(MF.suite == "fixed_budget", :).K))', ...
    [4 6 8 10 12 14 16]));
assert(all(abs(MF(MF.suite == "fixed_budget", :).requested_C - 400) < 1e-9));
assert(all(abs(MFT.corruption_rate - 0.04) < 1e-12) && ...
    all(MFT.K == 8) && all(MFT.T == 64000));
assert(isequal(sort(unique(MFC.corruption_rate))', (0:2:20)/100));
assert(all(MFC.K == 8) && all(MFC.T == 20000));
assert(height(USS) == 30 && all(USS.n == 30));
assert(height(USST) == 61 && all(USST.n == 30));
assert(all(USS.algorithm == "ucb_simplex_skip_known_cost"));
assert(all(USST.algorithm == "ucb_simplex_skip_known_cost"));
assert(all(USS.max_prefix_violation <= 1e-9));
assert(all(USS.pseudo_regret_ci95_lower <= USS.pseudo_regret_mean + 1e-12));
assert(all(USS.pseudo_regret_ci95_upper >= USS.pseudo_regret_mean - 1e-12));
assert(all(USST.cumulative_pseudo_regret_ci95_lower <= ...
    USST.cumulative_pseudo_regret_mean + 1e-12));
assert(all(USST.cumulative_pseudo_regret_ci95_upper >= ...
    USST.cumulative_pseudo_regret_mean - 1e-12));
assert(height(USSS) == 66 && all(USSS.n == 30));
assert(all(USSS.algorithm == "ucb_simplex_skip_known_cost"));
assert(all(USSS.max_prefix_violation <= 1e-9));
assert(all(USSS.pseudo_regret_ci95_lower <= ...
    USSS.pseudo_regret_mean + 1e-12));
assert(all(USSS.pseudo_regret_ci95_upper >= ...
    USSS.pseudo_regret_mean - 1e-12));
ussCoverage = USSS(USSS.suite == "corruption", :);
ussFixed = USSS(USSS.suite == "fixed_budget", :);
assert(height(ussCoverage) == 22 && isequal(sort(unique(ussCoverage.K))', [12 16]));
assert(all(groupcounts(ussCoverage.K) == 11));
assert(height(ussFixed) == 44 && all(ussFixed.K == 16));
assert(isequal(sort(unique(ussFixed.requested_C))', [200 400 600 800]));
assert(all(groupcounts(ussFixed.requested_C) == 11));
end


function make_large_k_corruption(S, G, C, U, UT, P, outputDir)
% Main-paper comparison requested in the frozen four-panel protocol:
% fixed-C and proportional-C trajectories, a K=8 attack-coverage sweep, and an
% arm-count comparison at fixed horizon and fixed C.  The compact 2-by-2
% layout is sized for one AAAI manuscript column.
fig = BwkPlot.newFigure(3.25, 3.82);
layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "ucb_simplex_skip_known_cost", ...
    "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'USS', 'Arm-UCB1', 'Arm-EXP3'};
% Stable, color-vision-friendly roles across the main and supplementary
% figures: proposed method red, structured comparator blue, and the two
% primitive-arm controls orange and teal.
colors = [P.red; P.blue; P.orange; P.teal];
markers = {'o', 's', '^', 'd'};
attackMagnitude = 0.2;

% (a) Fixed total corruption C=400 at K=8; each marker is an independent
% terminal-horizon experiment.
ax1 = nexttile(layout, 1); hold(ax1, 'on');
handles1 = gobjects(4,1);
for i = 1:4
    if i == 2
        source = U;
    else
        source = S;
    end
    cell = sortrows(source(source.suite == "fixed_budget" & source.K == 8 & ...
        source.algorithm == codes(i), :), 'T');
    assert(height(cell) == 12 && all(abs(cell.requested_C-400) < 1e-9));
    handles1(i) = BwkPlot.ciBand(ax1, cell.T, cell.pseudo_regret_mean, ...
        cell.pseudo_regret_ci95_lower, cell.pseudo_regret_ci95_upper, ...
        colors(i,:), '-', markers{i}, 1:height(cell), 0.09);
    set(handles1(i), 'LineWidth', 0.95, 'MarkerSize', 2.5);
end
xlabel(ax1, 'Horizon');
xlim(ax1, [0 66000]); xticks(ax1, [0 32000 64000]);
xticklabels(ax1, {'0','32000','64000'});
ylim(ax1, [0 7200]); yticks(ax1, [0 3000 6000]);
styleMainAxes(ax1); compactPanelLabel(ax1, '(a)', 9.2);

% (b) One K=8 trajectory with 20% of rounds attacked, hence C_t=0.04t.
ax2 = nexttile(layout, 2); hold(ax2, 'on');
handles2 = gobjects(4,1);
for i = 1:4
    if i == 2
        source = UT;
    else
        source = G;
    end
    cell = sortrows(source(source.algorithm == codes(i), :), 't');
    assert(height(cell) == 61 && all(abs(cell.corruption_rate-0.04) < 1e-12));
    markerIndices = unique([1, 7:6:height(cell), height(cell)]);
    handles2(i) = BwkPlot.ciBand(ax2, cell.t, ...
        cell.cumulative_pseudo_regret_mean, ...
        cell.cumulative_pseudo_regret_ci95_lower, ...
        cell.cumulative_pseudo_regret_ci95_upper, colors(i,:), '-', ...
        markers{i}, markerIndices, 0.09);
    set(handles2(i), 'LineWidth', 0.95, 'MarkerSize', 2.5);
end
xlabel(ax2, 'Round');
xlim(ax2, [0 66000]); xticks(ax2, [0 32000 64000]);
xticklabels(ax2, {'0','32000','64000'});
ylim(ax2, [0 8400]); yticks(ax2, [0 4000 8000]);
styleMainAxes(ax2); compactPanelLabel(ax2, '(b)', 9.2);

% (c) Frozen K=8 attack-coverage sweep at T=20,000.  Every attacked
% round contributes attackMagnitude to C, so coverage=(C/T)/attackMagnitude.
ax3 = nexttile(layout, 3); hold(ax3, 'on');
handles3 = gobjects(4,1);
for i = 1:4
    if i == 2
        source = U(U.suite == "corruption" & U.T == 20000, :);
    else
        source = C;
    end
    cell = sortrows(source(source.algorithm == codes(i), :), 'corruption_rate');
    assert(height(cell) == 11);
    coveragePercent = 100*cell.corruption_rate/attackMagnitude;
    handles3(i) = BwkPlot.ciBand(ax3, coveragePercent, ...
        cell.pseudo_regret_mean, cell.pseudo_regret_ci95_lower, ...
        cell.pseudo_regret_ci95_upper, colors(i,:), '-', markers{i}, ...
        1:height(cell), 0.09);
    set(handles3(i), 'LineWidth', 0.95, 'MarkerSize', 2.5);
end
xlabel(ax3, 'Attacked rounds (%)');
xlim(ax3, [-2.5 102.5]); xticks(ax3, [0 50 100]);
ylim(ax3, [1200 2625]); yticks(ax3, [1200 1800 2400]);
styleMainAxes(ax3);
panelLabel = compactPanelLabel(ax3, '(c)', 9.2);
% Keep the enlarged panel letter clear of the upper orange plateau.
set(panelLabel, 'Position', [0.975 0.04 0], ...
    'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom');
markTruncatedYAxis(ax3);

% (d) Arm-count comparison at fixed T=50,000 and C=400.
ax4 = nexttile(layout, 4); hold(ax4, 'on');
handles4 = gobjects(4,1);
for i = 1:4
    if i == 2
        source = U;
    else
        source = S;
    end
    cell = sortrows(source(source.suite == "fixed_budget" & source.T == 50000 & ...
        source.algorithm == codes(i), :), 'K');
    assert(height(cell) == 7 && all(abs(cell.requested_C-400) < 1e-9));
    handles4(i) = BwkPlot.ciBand(ax4, cell.K, cell.pseudo_regret_mean, ...
        cell.pseudo_regret_ci95_lower, cell.pseudo_regret_ci95_upper, ...
        colors(i,:), '-', markers{i}, 1:height(cell), 0.09);
    set(handles4(i), 'LineWidth', 0.95, 'MarkerSize', 2.5);
end
xlabel(ax4, 'Number of arms');
xlim(ax4, [3.5 16.5]); xticks(ax4, [4 8 12 16]);
ylim(ax4, [800 6100]); yticks(ax4, [1000 3000 5000]);
styleMainAxes(ax4); compactPanelLabel(ax4, '(d)', 9.2);
markTruncatedYAxis(ax4);

sharedY = ylabel(layout, 'Cumulative pseudo-regret');
BwkPlot.styleLayoutLabel(sharedY);
sharedY.FontSize = 9.2;

lgd = legend(ax1, handles1, labels, 'Orientation', 'horizontal', ...
    'NumColumns', 2, 'Box', 'on');
lgd.Layout.Tile = 'north';
BwkPlot.styleLegend(lgd, 9.2);
if isprop(lgd, 'ItemTokenSize')
    lgd.ItemTokenSize = [8, 5];
end

BwkPlot.exportFigure(fig, outputDir, 'large_k_corruption');
end


function make_supp_attack_coverage(S, U, P, outputDir)
% Appendix-only generalization of the main paper's K=8 attack-coverage panel.
% Two panels share a single manuscript column and one centered legend strip.
fig = BwkPlot.newFigure(3.25, 2.08);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "ucb_simplex_skip_known_cost", ...
    "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'USS', 'Arm-UCB1', 'Arm-EXP3'};
colors = [P.red; P.blue; P.orange; P.teal];
markers = {'o', 's', '^', 'd'};
attackMagnitude = 0.2;
armCounts = [12 16];
sharedHandles = gobjects(4,1);
legendAxes = gobjects(1);

for panel = 1:2
    ax = nexttile(layout, panel); hold(ax, 'on');
    handles = gobjects(4,1);
    for i = 1:4
        if i == 2
            source = U(U.suite == "corruption", :);
        else
            source = S;
        end
        cell = sortrows(source(source.K == armCounts(panel) & ...
            source.algorithm == codes(i), :), 'corruption_rate');
        assert(height(cell) == 11);
        coveragePercent = 100*cell.corruption_rate/attackMagnitude;
        handles(i) = BwkPlot.ciBand(ax, coveragePercent, ...
            cell.pseudo_regret_mean, cell.pseudo_regret_ci95_lower, ...
            cell.pseudo_regret_ci95_upper, colors(i,:), '-', markers{i}, ...
            1:height(cell), 0.075);
        set(handles(i), 'LineWidth', 0.95, 'MarkerSize', 2.2);
    end
    xlabel(ax, 'Attacked rounds (%)');
    ylabel(ax, 'Cumulative regret');
    xlim(ax, [-2.5 102.5]); xticks(ax, [0 50 100]);
    if panel == 1
        ylim(ax, [1700 2525]); yticks(ax, [1800 2000 2200 2400]);
    else
        ylim(ax, [1950 2525]); yticks(ax, [2000 2200 2400]);
    end
    styleDenseAxes(ax);
    panelTitle = title(ax, sprintf('(%c)  %d arms', ...
        char('a'+panel-1), armCounts(panel)));
    set(panelTitle, 'FontName', 'Times New Roman', 'FontSize', 9.2, ...
        'FontWeight', 'bold', 'Color', [0 0 0]);
    if panel == 1
        sharedHandles = handles;
        legendAxes = ax;
    end
end
lgd = legend(legendAxes, sharedHandles, labels, ...
    'Orientation', 'horizontal', 'NumColumns', 2);
styleDenseLegend(lgd, 9.2);
lgd.Layout.Tile = 'north';
BwkPlot.exportFigure(fig, outputDir, 'supp_attack_coverage');
end


function make_large_k_fixed_budget(S, U, P, outputDir)
% Four fixed budgets on the K=16 family.  Linear axes begin at zero and every
% separately simulated terminal horizon is marked.  The four panels share one
% full-width row and one centered legend strip.
fig = BwkPlot.newFigure(6.75, 2.22);
layout = tiledlayout(fig, 1, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "ucb_simplex_skip_known_cost", ...
    "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'USS', 'Arm-UCB1', 'Arm-EXP3'};
colors = [P.red; P.blue; P.orange; P.teal];
markers = {'o', 's', '^', 'd'};
budgets = [200 400 600 800];
sharedHandles = gobjects(4,1);
legendAxes = gobjects(1);

for panel = 1:4
    ax = nexttile(layout, panel); hold(ax, 'on');
    handles = gobjects(4,1);
    for i = 1:4
        if i == 2
            source = U(U.suite == "fixed_budget", :);
        else
            source = S;
        end
        cell = sortrows(source(source.algorithm == codes(i) & ...
            abs(source.requested_C-budgets(panel)) < 1e-9, :), 'T');
        assert(height(cell) == 11);
        handles(i) = BwkPlot.ciBand(ax, cell.T, cell.pseudo_regret_mean, ...
            cell.pseudo_regret_ci95_lower, cell.pseudo_regret_ci95_upper, ...
            colors(i,:), '-', markers{i}, 1:height(cell), 0.075);
        set(handles(i), 'LineWidth', 1.0, 'MarkerSize', 2.4);
    end
    xlabel(ax, 'Horizon');
    ylabel(ax, 'Cumulative regret');
    xlim(ax, [0 66000]); xticks(ax, [0 32000 64000]);
    xticklabels(ax, {'0','32000','64000'});
    ylim(ax, [0 8000]); yticks(ax, [0 4000 8000]);
    styleDenseAxes(ax);
    compactPanelLabel(ax, sprintf('(%c)  C=%d', char('a'+panel-1), ...
        budgets(panel)), 9.2);
    if panel == 1
        sharedHandles = handles;
        legendAxes = ax;
    end
end
lgd = legend(legendAxes, sharedHandles, labels, ...
    'Orientation', 'horizontal', 'NumColumns', 4);
styleDenseLegend(lgd, 9.2);
if isprop(lgd, 'ItemTokenSize')
    lgd.ItemTokenSize = [10, 6];
end
lgd.Layout.Tile = 'north';
BwkPlot.exportFigure(fig, outputDir, 'supp_fixed_budget');
end


function make_supp_mechanism_ablation(S, D, P, outputDir)
% Mechanism-focused ablation and a non-cloned heterogeneous binding family.
assert(height(S) == 32 && all(S.n == 30));
assert(height(D) == 24 && all(D.n == 30));
fig = BwkPlot.newFigure(3.25, 1.92);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) Paired difference controls for the common vertex representation.
ax1 = nexttile(layout, 1); hold(ax1, 'on');
yline(ax1, 0, '--', 'Color', [0.35 0.35 0.35], 'LineWidth', 0.70, ...
    'HandleVisibility', 'off');
families = ["canonical_binding_k8", "heterogeneous_binding_k8"];
familyLabels = {'Canonical', 'Heterogeneous'};
familyColors = [P.red; P.blue];
familyMarkers = {'o', 's'};
handles1 = gobjects(2,1);
for i = 1:2
    cell = sortrows(D(D.family == families(i) & ...
        D.comparison == "basis_barbar_minus_vertex_ucb", :), ...
        'attacked_round_fraction');
    assert(height(cell) == 4);
    handles1(i) = BwkPlot.ciBand(ax1, 100*cell.attacked_round_fraction, ...
        100*cell.regret_over_T_difference_mean, ...
        100*cell.regret_over_T_difference_ci95_lower, ...
        100*cell.regret_over_T_difference_ci95_upper, familyColors(i,:), ...
        '-', familyMarkers{i}, 1:height(cell), 0.09);
    set(handles1(i), 'LineWidth', 0.95, 'MarkerSize', 2.4);
end
xlabel(ax1, 'Attacked rounds (%)');
ylabel(ax1, 'Difference / horizon (%)');
xlim(ax1, [-4 84]); xticks(ax1, [0 40 80]);
ylim(ax1, [-4.5 5.5]); yticks(ax1, [-4 0 4]);
styleDenseAxes(ax1); compactPanelLabel(ax1, '(a)', 7.2);
lgd1 = legend(ax1, handles1, familyLabels, 'Location', 'northeast');
styleDenseLegend(lgd1, 5.0);

% (b) Absolute regret on the heterogeneous family.
ax2 = nexttile(layout, 2); hold(ax2, 'on');
codes = ["basis_barbar", "vertex_ucb", "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'Vertex-UCB', 'Arm-UCB1', 'Arm-EXP3'};
colors = [P.red; P.magenta; P.blue; P.teal];
markers = {'o', 'd', '^', 's'};
handles2 = gobjects(4,1);
for i = 1:4
    cell = sortrows(S(S.family == "heterogeneous_binding_k8" & ...
        S.algorithm == codes(i), :), 'attacked_round_fraction');
    assert(height(cell) == 4);
    handles2(i) = BwkPlot.ciBand(ax2, 100*cell.attacked_round_fraction, ...
        cell.pseudo_regret_mean, cell.pseudo_regret_ci95_lower, ...
        cell.pseudo_regret_ci95_upper, colors(i,:), '-', markers{i}, ...
        1:height(cell), 0.07);
    set(handles2(i), 'LineWidth', 0.90, 'MarkerSize', 2.2);
end
xlabel(ax2, 'Attacked rounds (%)');
ylabel(ax2, 'Cumulative regret');
xlim(ax2, [-4 84]); xticks(ax2, [0 40 80]);
ylim(ax2, [1300 2225]); yticks(ax2, [1400 1800 2200]);
styleDenseAxes(ax2); compactPanelLabel(ax2, '(b)', 7.2);
markTruncatedYAxis(ax2);
lgd2 = legend(ax2, handles2, labels, 'Location', 'southeast');
styleDenseLegend(lgd2, 4.8);

BwkPlot.exportFigure(fig, outputDir, 'supp_mechanism_ablation');
end


function make_main(S, C, G, R, P, outputDir)
fig = BwkPlot.newFigure(6.75, 2.34);
layout = tiledlayout(fig, 1, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'Arm-UCB1', 'Arm-EXP3'};
colors = [P.red; P.blue; P.teal];
markers = {'o', '^', 's'};
styles = {'-', '-', '-'};
attackMagnitude = 0.2;

ax1 = nexttile(layout, 1); hold(ax1, 'on');
handles = gobjects(3,1);
for i = 1:3
    cell = sortrows(G(G.algorithm == codes(i), :), 't');
    assert(height(cell) == 50 && all(abs(cell.corruption_rate - 0.12) < 1e-12));
    markerIndices = unique([1, 10:10:height(cell), height(cell)]);
    handles(i) = BwkPlot.ciBand(ax1, cell.t, ...
        cell.cumulative_pseudo_regret_mean, ...
        cell.cumulative_pseudo_regret_ci95_lower, ...
        cell.cumulative_pseudo_regret_ci95_upper, ...
        colors(i,:), styles{i}, markers{i}, markerIndices, 0.13);
end
xlabel(ax1, 'Round');
ylabel(ax1, 'Cumulative pseudo-regret');
xlim(ax1, [0, 20500]);
xticks(ax1, [0 10000 20000]);
xticklabels(ax1, {'0','10000','20000'});
xtickangle(ax1, 0);
ylim(ax1, [0, 2700]); yticks(ax1, [0 600 1200 1800 2400]);
insidePanelLabel(ax1, '(a)'); BwkPlot.styleAxes(ax1);
legendA = legend(ax1, handles, labels, 'Location', 'northwest', ...
    'Orientation', 'vertical', 'NumColumns', 1, 'Box', 'off');
BwkPlot.styleLegend(legendA, 6.7);
legendA.Units = 'normalized';
legendAPosition = legendA.Position;
legendAPosition(2) = legendAPosition(2) - 0.035;
legendA.Position = legendAPosition;

ax2 = nexttile(layout, 2); hold(ax2, 'on');
rateHandles = gobjects(4,1);
fixedBudgets = [0, 200, 400, 800];
rateLabels = {'C=0', 'C=200', 'C=400', 'C=800'};
rateColors = [P.gray; P.teal; P.blue; P.magenta];
rateMarkers = {'o', 'd', 's', '^'};
rateStyles = {'-', '-', '-', '-'};
for i = 1:4
    cell = sortrows(R(abs(R.requested_C-fixedBudgets(i)) < 1e-9, :), 'T');
    assert(height(cell) == 16);
    rateHandles(i) = sparse_horizon_curve(ax2, cell.T, ...
        cell.pseudo_regret_mean, cell.T.*cell.regret_over_T_ci95_lower, ...
        cell.T.*cell.regret_over_T_ci95_upper, rateColors(i,:), ...
        rateMarkers{i}, rateStyles{i});
end
xlabel(ax2, 'Horizon');
ylabel(ax2, 'Terminal cumulative pseudo-regret');
xlim(ax2, [2000, 66000]);
xticks(ax2, [4000 32000 64000]);
xticklabels(ax2, {'4000','32000','64000'});
xtickangle(ax2, 0);
ylim(ax2, [0, 1000]);
yticks(ax2, [0 250 500 750 1000]);
yticklabels(ax2, {'0','250','500','750','1000'});
insidePanelLabel(ax2, '(b)'); BwkPlot.styleAxes(ax2);
rateLegend = legend(ax2, rateHandles, rateLabels, 'Location', 'southeast', ...
    'Orientation', 'vertical', 'NumColumns', 2, 'Box', 'off');
BwkPlot.styleLegend(rateLegend, 7.1);

ax3 = nexttile(layout, 3); hold(ax3, 'on');
patch(ax3, [97.5 102.5 102.5 97.5], [0 0 14 14], P.lightgray, ...
    'FaceAlpha', 0.18, 'EdgeColor', 'none', 'HandleVisibility', 'off');
stressHandles = gobjects(3,1);
for i = 1:3
    cell = sortrows(S(S.algorithm == codes(i), :), 'corruption_rate');
    assert(height(cell) == 21);
    x = 100*cell.corruption_rate/attackMagnitude;
    y = cell.regret_over_T_mean;
    lo = cell.regret_over_T_ci95_lower;
    hi = cell.regret_over_T_ci95_upper;
    stressHandles(i) = sparse_ci_curve(ax3, x, 100*y, 100*lo, 100*hi, ...
        colors(i,:), markers{i}, styles{i});
end
xlabel(ax3, 'Attacked-round fraction (%)');
ylabel(ax3, 'Normalized pseudo-regret (%)');
xlim(ax3, [-2, 103]); xticks(ax3, [0 20 40 60 80 100]);
ylim(ax3, [0, 14]); yticks(ax3, [0 3.5 7 10.5 14]);
insidePanelLabel(ax3, '(c)'); BwkPlot.styleAxes(ax3);
legendC = legend(ax3, stressHandles, labels, 'Location', 'southeast', ...
    'Orientation', 'vertical', 'NumColumns', 1, 'Box', 'off');
BwkPlot.styleLegend(legendC, 6.7);

primary = C(C.comparison == "basis_barbar_minus_primitive_ucb1" & ...
    ismembertol(C.corruption_rate, [0.08 0.12 0.16], 1e-12), :);
assert(height(primary) == 3 && all(primary.regret_over_T_difference_ci95_upper < 0));
highCorruption = C(C.comparison == "basis_barbar_minus_primitive_exp3" & ...
    ismembertol(C.corruption_rate, 0.16, 1e-12), :);
assert(height(highCorruption) == 1 && ...
    highCorruption.regret_over_T_difference_ci95_upper < 0);

BwkPlot.exportFigure(fig, outputDir, 'bandit_benchmark_main');
end


function make_rate_diagnostic(R, P, outputDir)
fig = BwkPlot.newFigure(6.75, 2.30);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
fixedBudgets = [0, 200, 400, 800];
labels = {'C=0', 'C=200', 'C=400', 'C=800'};
colors = [P.gray; P.teal; P.blue; P.magenta];
markers = {'o', 'd', 's', '^'};
styles = {'-', '-', '-', '-'};

ax1 = nexttile(layout, 1); hold(ax1, 'on');
handles1 = gobjects(4,1);
for i = 1:4
    cell = sortrows(R(abs(R.requested_C-fixedBudgets(i)) < 1e-9, :), 'T');
    assert(height(cell) == 16);
    lo = cell.T .* cell.regret_over_T_ci95_lower;
    hi = cell.T .* cell.regret_over_T_ci95_upper;
    handles1(i) = sparse_horizon_curve(ax1, cell.T, ...
        cell.pseudo_regret_mean, lo, hi, colors(i,:), markers{i}, styles{i});
end
xlabel(ax1, 'Horizon');
ylabel(ax1, 'Terminal cumulative pseudo-regret');
xlim(ax1, [2000, 66000]);
xticks(ax1, [4000 32000 64000]);
xticklabels(ax1, {'4000','32000','64000'});
xtickangle(ax1, 0);
ylim(ax1, [0, 1000]); yticks(ax1, [0 250 500 750 1000]);
insidePanelLabel(ax1, '(a)'); BwkPlot.styleAxes(ax1);
legend1 = legend(ax1, handles1, labels, 'Location', 'southeast', ...
    'Orientation', 'vertical', 'NumColumns', 2);
BwkPlot.styleLegend(legend1, 7.1);

ax2 = nexttile(layout, 2); hold(ax2, 'on');
handles2 = gobjects(4,1);
for i = 1:4
    cell = sortrows(R(abs(R.requested_C-fixedBudgets(i)) < 1e-9, :), 'T');
    handles2(i) = sparse_horizon_curve(ax2, cell.T, 100*cell.regret_over_T_mean, ...
        100*cell.regret_over_T_ci95_lower, 100*cell.regret_over_T_ci95_upper, ...
        colors(i,:), markers{i}, styles{i});
end
xlabel(ax2, 'Horizon');
ylabel(ax2, 'Normalized pseudo-regret (%)');
xlim(ax2, [2000, 66000]);
xticks(ax2, [4000 32000 64000]);
xticklabels(ax2, {'4000','32000','64000'});
xtickangle(ax2, 0);
ylim(ax2, [0, 11]); yticks(ax2, [0 2 4 6 8 10]);
insidePanelLabel(ax2, '(b)'); BwkPlot.styleAxes(ax2);
legend2 = legend(ax2, handles2, labels, 'Location', 'northeast', ...
    'Orientation', 'vertical', 'NumColumns', 2);
BwkPlot.styleLegend(legend2, 7.1);
BwkPlot.exportFigure(fig, outputDir, 'bandit_benchmark_rate_multic');
end


function h = sparse_horizon_curve(ax, x, y, lo, hi, color, marker, lineStyle)
x = x(:); y = y(:); lo = lo(:); hi = hi(:);
assert(numel(x) == 16 && all(lo <= y + 1e-12) && all(y <= hi + 1e-12));
selected = unique(round(linspace(1, numel(x), 6)));
h = BwkPlot.ciBand(ax, x, y, lo, hi, color, lineStyle, marker, selected, 0.10);
end


function insidePanelLabel(ax, label)
text(ax, 0.012, 0.985, label, 'Units', 'normalized', ...
    'FontName', 'Times New Roman', 'FontSize', 9.6, ...
    'FontWeight', 'bold', 'Color', [0 0 0], ...
    'HorizontalAlignment', 'left', 'VerticalAlignment', 'top', ...
    'Clipping', 'off');
end


function labelHandle = compactPanelLabel(ax, label, fontSize)
% Small, in-panel title for dense AAAI multi-panel figures.
if nargin < 3
    fontSize = 8.2;
end
labelHandle = text(ax, 0.025, 0.975, label, 'Units', 'normalized', ...
    'FontName', 'Times New Roman', 'FontSize', fontSize, ...
    'FontWeight', 'bold', 'Color', [0 0 0], ...
    'HorizontalAlignment', 'left', 'VerticalAlignment', 'top', ...
    'Clipping', 'off');
end


function styleDenseAxes(ax)
% Ordinary text remains at least 9 pt after the final manuscript scaling.
BwkPlot.styleAxes(ax);
set(ax, 'FontSize', 9.2, 'LineWidth', 0.60, 'TickLength', [0.018 0.018], ...
    'XTickLabelRotation', 0);
ax.XLabel.FontSize = 9.2;
ax.YLabel.FontSize = 9.2;
end


function styleMainAxes(ax)
% Typography for the 1.4-inch panels in the single-column main figure.
BwkPlot.styleAxes(ax);
set(ax, 'FontSize', 9.2, 'LineWidth', 0.65, 'TickLength', [0.018 0.018], ...
    'XTickLabelRotation', 0);
ax.XLabel.FontSize = 9.2;
ax.YLabel.FontSize = 9.2;
end


function markTruncatedYAxis(ax)
% Two short slashes make a nonzero lower limit explicit without obscuring data.
limitsX = xlim(ax);
limitsY = ylim(ax);
rangeX = diff(limitsX);
rangeY = diff(limitsY);
x = limitsX(1) + [0.010 0.035]*rangeX;
y1 = limitsY(1) + [0.018 0.050]*rangeY;
y2 = limitsY(1) + [0.060 0.092]*rangeY;
plot(ax, x, y1, '-', 'Color', [0 0 0], 'LineWidth', 0.85, ...
    'HandleVisibility', 'off', 'Clipping', 'off');
plot(ax, x, y2, '-', 'Color', [0 0 0], 'LineWidth', 0.85, ...
    'HandleVisibility', 'off', 'Clipping', 'off');
end


function styleDenseLegend(lgd, fontSize)
if nargin < 2
    fontSize = 5.6;
end
BwkPlot.styleLegend(lgd, fontSize);
if isprop(lgd, 'ItemTokenSize')
    lgd.ItemTokenSize = [8, 5];
end
end


function [x, y, lo, hi] = corruption_curve(S, A, algorithm, metric, functional)
positive = sortrows(A(A.suite == "corruption" & A.algorithm == algorithm & ...
    A.attack_functional == string(functional), :), 'corruption_rate');
assert(height(positive) == 20);
clean = S(S.suite == "corruption" & S.algorithm == algorithm & S.attack == "none", :);
assert(height(clean) == 1);
x = [0; 100*positive.corruption_rate];
if strcmp(metric, 'regret_over_T')
    y = [clean.regret_over_T_mean; positive.regret_over_T_mean];
    lo = [clean.regret_over_T_ci95_lower; positive.regret_over_T_ci95_lower];
    hi = [clean.regret_over_T_ci95_upper; positive.regret_over_T_ci95_upper];
else
    y = [0; positive.surcharge_over_T_mean];
    lo = [0; positive.surcharge_over_T_ci95_lower];
    hi = [0; positive.surcharge_over_T_ci95_upper];
end
end


function h = sparse_ci_curve(ax, x, y, lo, hi, color, marker, lineStyle)
x = x(:); y = y(:); lo = lo(:); hi = hi(:);
assert(all(lo <= y + 1e-12) && all(y <= hi + 1e-12));
selected = unique([1; find(ismembertol(x, [4 8 12 16 20], 1e-10)); numel(x)]);
h = BwkPlot.ciBand(ax, x, y, lo, hi, color, lineStyle, marker, selected, 0.12);
end


function make_tail_and_attack_map(A, C, P, outputDir)
fig = BwkPlot.newFigure(6.75, 2.50);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "vertex_ucb", "explore_then_commit"];
labels = {'Vertex-BARBAR', 'UCB1', 'ETC'};
colors = [P.red; P.blue; P.teal];
markers = {'o', '^', 's'}; styles = {'-', '-', '-'};

ax1 = nexttile(layout, 1); hold(ax1, 'on');
handles = gobjects(3,1);
for i = 1:3
    cell = sortrows(A(A.suite == "corruption" & A.algorithm == codes(i) & ...
        A.attack_functional == "max_over_attacks", :), 'corruption_rate');
    x = [0; 100*cell.corruption_rate];
    y = [0; 100*cell.surcharge_over_T_q90];
    selected = unique([1; find(ismembertol(x, [4 8 12 16 20], 1e-10)); numel(x)]);
    face = colors(i,:);
    handles(i) = plot(ax1, x, y, 'Color', colors(i,:), 'LineStyle', styles{i}, ...
        'LineWidth', 1.45, 'Marker', markers{i}, 'MarkerIndices', selected, ...
        'MarkerSize', 3.4, 'MarkerFaceColor', face, 'MarkerEdgeColor', colors(i,:));
end
xlabel(ax1, 'Corruption rate (%)');
ylabel(ax1, 'Normalized 90th-pct. worst surcharge (%)');
xlim(ax1, [-0.4, 20.6]); xticks(ax1, [0 4 8 12 16 20]);
ylim(ax1, [0, 14]); yticks(ax1, [0 3.5 7 10.5 14]);
BwkPlot.panelLabel(ax1, '(a)'); BwkPlot.styleAxes(ax1);
lgd = legend(ax1, handles, labels, 'Orientation', 'horizontal', ...
    'NumColumns', 3, 'Box', 'off');
BwkPlot.styleLegend(lgd, 8.1); lgd.Layout.Tile = 'north';

ax2 = nexttile(layout, 2);
attacks = ["prefix", "distributed", "history_adaptive", "suffix"];
matrix = nan(4,20);
for i = 1:4
    cell = sortrows(C(C.suite == "corruption" & C.attack == attacks(i) & ...
        C.comparison == "basis_barbar_minus_vertex_ucb", :), 'corruption_rate');
    assert(height(cell) == 20);
    matrix(i,:) = 100*cell.surcharge_over_T_difference_mean';
end
imagesc(ax2, 1:20, 1:4, matrix);
limit = max(abs(matrix), [], 'all'); caxis(ax2, [-limit limit]);
colormap(ax2, divergent_map(257, P.blue, P.orange));
cb = colorbar(ax2, 'eastoutside');
cb.Label.String = 'BARBAR - UCB surcharge (% T)';
cb.Label.FontName = 'Times New Roman'; cb.Label.FontSize = 8.8;
set(ax2, 'YDir', 'reverse');
xlabel(ax2, 'Corruption rate (%)');
ylabel(ax2, 'Attack timing');
xticks(ax2, [1 4 8 12 16 20]);
yticks(ax2, 1:4); yticklabels(ax2, {'Prefix','Distributed','History-adaptive','Suffix'});
BwkPlot.panelLabel(ax2, '(b)'); BwkPlot.styleAxes(ax2);
set(ax2, 'YGrid', 'off', 'XGrid', 'off', 'Box', 'on');
BwkPlot.exportFigure(fig, outputDir, 'bandit_benchmark_tail_map');
end


function map = divergent_map(n, negativeColor, positiveColor)
half = floor(n/2);
left = [linspace(negativeColor(1),1,half+1)', ...
        linspace(negativeColor(2),1,half+1)', ...
        linspace(negativeColor(3),1,half+1)'];
right = [linspace(1,positiveColor(1),n-half)', ...
         linspace(1,positiveColor(2),n-half)', ...
         linspace(1,positiveColor(3),n-half)'];
map = [left(1:end-1,:); right];
end


function make_gap_sensitivity(A, P, outputDir)
fig = BwkPlot.newFigure(3.25, 2.34); ax = axes(fig); hold(ax, 'on');
codes = ["basis_barbar", "vertex_ucb", "explore_then_commit"];
labels = {'Vertex-BARBAR', 'UCB1', 'ETC'};
colors = [P.red; P.blue; P.teal]; markers = {'o','^','s'}; styles = {'-','-','-'};
handles = gobjects(3,1);
for i = 1:3
    cell = sortrows(A(A.suite == "difficulty" & A.algorithm == codes(i) & ...
        A.attack_functional == "max_over_attacks" & ...
        abs(A.corruption_rate-0.12) < 1e-12, :), 'minimum_vertex_gap');
    assert(height(cell) == 9);
    handles(i) = BwkPlot.ciLine(ax, cell.minimum_vertex_gap, ...
        100*cell.surcharge_over_T_mean, 100*cell.surcharge_over_T_ci95_lower, ...
        100*cell.surcharge_over_T_ci95_upper, colors(i,:), markers{i}, styles{i}, 1.1);
end
xlabel(ax, 'Minimum positive vertex gap');
ylabel(ax, 'Normalized worst-rule surcharge (%)');
xlim(ax, [0.02,0.13]); xticks(ax, [0.025 0.05 0.075 0.10 0.125]);
ylim(ax, [0, 13]); yticks(ax, [0 3 6 9 12]);
BwkPlot.styleAxes(ax);
lgd = legend(ax, handles, labels, 'Location', 'northwest'); BwkPlot.styleLegend(lgd, 8.0);
BwkPlot.exportFigure(fig, outputDir, 'bandit_benchmark_gap');
end


function make_fixed_c(S, P, outputDir)
fig = BwkPlot.newFigure(6.75, 4.25);
layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'Arm-UCB1', 'Arm-EXP3'};
colors = [P.red; P.blue; P.teal]; markers = {'o','^','s'}; styles = {'-','-','-'};
fixedBudgets = [200, 400, 600, 800];
panelLabels = {'(a)', '(b)', '(c)', '(d)'};
panelHandles = gobjects(3,4);
for panel = 1:4
    ax = nexttile(layout, panel); hold(ax, 'on');
    for i = 1:3
        cell = sortrows(S(S.algorithm == codes(i) & ...
            abs(S.requested_C-fixedBudgets(panel)) < 1e-9, :), 'T');
        assert(height(cell) == 16);
        h = dense_horizon_curve(ax, cell.T, cell.pseudo_regret_mean, ...
            cell.pseudo_regret_ci95_lower, cell.pseudo_regret_ci95_upper, ...
            colors(i,:), markers{i}, styles{i});
        panelHandles(i,panel) = h;
    end
    xlim(ax, [2000,66000]);
    xticks(ax, [4000 32000 64000]);
    xticklabels(ax, {'4000','32000','64000'});
    xtickangle(ax, 0);
    xlabel(ax, 'Horizon');
    ylim(ax, [0,5500]);
    yticks(ax, [0 2000 4000]);
    yticklabels(ax, {'0','2000','4000'});
    BwkPlot.styleAxes(ax);
    text(ax, 0.03, 0.93, sprintf('%s  C = %d', panelLabels{panel}, fixedBudgets(panel)), ...
        'Units', 'normalized', 'Interpreter', 'tex', 'FontName', 'Times New Roman', ...
        'FontSize', 8.3, 'FontWeight', 'bold', 'HorizontalAlignment', 'left', ...
        'VerticalAlignment', 'top');
    legendLocation = 'north';
    panelLegend = legend(ax, panelHandles(:,panel), labels, ...
        'Location', legendLocation, 'Orientation', 'vertical', 'NumColumns', 1);
    BwkPlot.styleLegend(panelLegend, 7.0);
    if panel == 1 || panel == 3
        ylabel(ax, 'Cumulative pseudo-regret');
    end
end
BwkPlot.exportFigure(fig, outputDir, 'bandit_benchmark_fixed_c');
end


function h = dense_horizon_curve(ax, x, y, lo, hi, color, marker, lineStyle)
x = x(:); y = y(:); lo = lo(:); hi = hi(:);
assert(numel(x) == 16 && all(lo <= y + 1e-12) && all(y <= hi + 1e-12));
selected = unique([1:2:numel(x), numel(x)]);
h = BwkPlot.ciBand(ax, x, y, lo, hi, color, lineStyle, marker, selected, 0.10);
end


function make_fixed_c_cumulative_linear(S, P, outputDir)
% Full cumulative-regret view retained as a reproducibility diagnostic.
fig = BwkPlot.newFigure(6.75, 2.34);
layout = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
codes = ["basis_barbar", "primitive_ucb1", "primitive_exp3"];
labels = {'Vertex-BARBAR', 'Arm-UCB1', 'Arm-EXP3'};
colors = [P.red; P.blue; P.teal]; markers = {'o','^','s'}; styles = {'-','-','-'};
fixedBudgets = [200, 800]; panelHandles = gobjects(3,2);
for panel = 1:2
    ax = nexttile(layout, panel); hold(ax, 'on');
    for i = 1:3
        cell = sortrows(S(S.algorithm == codes(i) & ...
            abs(S.requested_C-fixedBudgets(panel)) < 1e-9, :), 'T');
        h = sparse_horizon_curve(ax, cell.T, cell.pseudo_regret_mean, ...
            cell.pseudo_regret_ci95_lower, cell.pseudo_regret_ci95_upper, ...
            colors(i,:), markers{i}, styles{i});
        panelHandles(i,panel) = h;
    end
    xlim(ax, [2000,66000]);
    xticks(ax, [4000 32000 64000]);
    xticklabels(ax, {'4000','32000','64000'});
    xtickangle(ax, 0);
    xlabel(ax, 'Horizon');
    ylim(ax, [0,6000]); yticks(ax, [0 2000 4000 6000]);
    BwkPlot.styleAxes(ax);
    text(ax, 0.03, 0.94, sprintf('(%c)  C = %d', char('a'+panel-1), fixedBudgets(panel)), ...
        'Units', 'normalized', 'Interpreter', 'tex', 'FontName', 'Times New Roman', ...
        'FontSize', 8.3, 'FontWeight', 'bold', 'HorizontalAlignment', 'left', ...
        'VerticalAlignment', 'top');
    if panel == 1
        legendLocation = 'northeast';
    else
        legendLocation = 'southwest';
    end
    panelLegend = legend(ax, panelHandles(:,panel), labels, ...
        'Location', legendLocation, 'Orientation', 'vertical', 'NumColumns', 1);
    BwkPlot.styleLegend(panelLegend, 7.0);
end
sharedY = ylabel(layout, 'Cumulative pseudo-regret');
BwkPlot.styleLayoutLabel(sharedY);
BwkPlot.exportFigure(fig, outputDir, 'bandit_benchmark_fixed_c_cumulative_linear');
end
