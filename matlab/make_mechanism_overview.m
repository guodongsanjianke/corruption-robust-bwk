function make_mechanism_overview()
%MAKE_MECHANISM_OVERVIEW Draw the one-round filtration used by Vertex-BARBAR.
% The schematic contains no experimental data and uses the same typography
% and export path as the manuscript plots.

thisDir = fileparts(mfilename('fullpath'));
outputDir = fullfile(thisDir, 'figures');
if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

P = BwkPlot.palette();
fig = BwkPlot.newFigure(3.25, 0.78);
ax = axes(fig, 'Position', [0 0 1 1], 'Visible', 'off');
hold(ax, 'on');
xlim(ax, [0 1]);
ylim(ax, [0 1]);

boxX = [0.015, 0.265, 0.515, 0.765];
boxW = 0.205;
boxY = 0.08;
boxH = 0.84;
faces = [0.96 0.96 0.96; 1.00 0.94 0.92; 0.93 0.96 1.00; 0.94 0.97 0.94];
edges = [0.45 0.45 0.45; P.red; P.blue; P.teal];
titles = {{'Clean', 'sample'}, 'Adversary', {'Private', 'label'}, 'Mechanical'};
bodies = {'draw R_t', {'fix', 'corruption'}, 'draw B_t', 'play A_t'};

for i = 1:4
    rectangle(ax, 'Position', [boxX(i), boxY, boxW, boxH], ...
        'Curvature', 0.08, 'FaceColor', faces(i,:), ...
        'EdgeColor', edges(i,:), 'LineWidth', 0.85);
    text(ax, boxX(i)+boxW/2, boxY+0.64, titles{i}, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontName', 'Times New Roman', 'FontSize', 9.2, ...
        'FontWeight', 'bold', 'Color', [0.12 0.12 0.12], ...
        'Interpreter', 'tex');
    text(ax, boxX(i)+boxW/2, boxY+0.21, bodies{i}, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
        'FontName', 'Times New Roman', 'FontSize', 9.2, ...
        'Color', [0.15 0.15 0.15], 'Interpreter', 'tex');
end

for i = 1:3
    x0 = boxX(i)+boxW+0.009;
    x1 = boxX(i+1)-0.009;
    annotation(fig, 'arrow', [x0 x1], [0.50 0.50], ...
        'Color', [0.30 0.30 0.30], 'LineWidth', 0.8, ...
        'HeadLength', 5, 'HeadWidth', 5);
end

BwkPlot.exportFigure(fig, outputDir, 'mechanism_overview');
end
