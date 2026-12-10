classdef BwkPlot
    %BWKPLOT Shared publication style for the corrupted-BwK figures.
    % The helper changes presentation only: callers pass the already
    % aggregated means and confidence limits read from verified CSV files.

    methods (Static)
        function P = palette()
            % Tableau-style categorical palette used by the reference plots.
            % Curves share a solid stroke and remain distinguishable by marker.
            P.blue = [0.1216, 0.4667, 0.7059];
            P.orange = [1.0000, 0.4980, 0.0549];
            P.teal = [0.1725, 0.6275, 0.1725];
            P.red = [0.8392, 0.1529, 0.1569];
            P.magenta = [0.5804, 0.4039, 0.7412];
            P.cyan = [0.3373, 0.7059, 0.9137];
            P.yellow = [0.9412, 0.8941, 0.2588];
            P.gray = [0.28, 0.28, 0.28];
            P.midgray = [0.58, 0.58, 0.58];
            P.lightgray = [0.76, 0.76, 0.76];
            P.grid = [0.88, 0.88, 0.88];
            P.attack = [P.blue; P.orange; P.teal; P.red; P.magenta];
            P.condition = [P.gray; P.blue; P.magenta];
        end

        function fig = newFigure(width, height)
            fig = figure('Visible', 'off', 'Color', 'white', ...
                'Units', 'inches', 'Position', [0.5, 0.5, width, height], ...
                'PaperPositionMode', 'auto', 'Renderer', 'painters', ...
                'InvertHardcopy', 'off');
        end

        function h = ciLine(ax, x, y, lower, upper, color, marker, lineStyle, lineWidth)
            %CILINE Draw a restrained 95% CI ribbon and prominent mean curve.
            x = x(:); y = y(:); lower = lower(:); upper = upper(:);
            assert(numel(x) == numel(y) && numel(y) == numel(lower) && ...
                numel(lower) == numel(upper));
            assert(all(isfinite([x; y; lower; upper])));
            assert(all(lower <= y + 1e-12) && all(y <= upper + 1e-12));
            [x, order] = sort(x);
            y = y(order); lower = lower(order); upper = upper(order);
            markerIndices = unique(round(linspace(1, numel(x), min(6, numel(x)))));
            fill(ax, [x; flipud(x)], [lower; flipud(upper)], color, ...
                'FaceAlpha', 0.12, 'EdgeColor', 'none', ...
                'HandleVisibility', 'off');
            h = plot(ax, x, y, 'Color', color, 'Marker', marker, ...
                'MarkerIndices', markerIndices, 'LineStyle', lineStyle, ...
                'LineWidth', max(1.25, 1.05*lineWidth), 'MarkerSize', 3.2, ...
                'MarkerFaceColor', color, 'MarkerEdgeColor', color);
        end

        function h = ciBand(ax, x, y, lower, upper, color, lineStyle, marker, markerIndices, ribbonAlpha)
            %CIBAND Mean curve with a low-ink pointwise confidence ribbon.
            if nargin < 10
                ribbonAlpha = 0.12;
            end
            x = x(:); y = y(:); lower = lower(:); upper = upper(:);
            assert(numel(x) == numel(y) && numel(y) == numel(lower) && ...
                numel(lower) == numel(upper));
            assert(all(isfinite([x; y; lower; upper])));
            assert(all(lower <= y + 1e-12) && all(y <= upper + 1e-12));
            [x, order] = sort(x);
            y = y(order); lower = lower(order); upper = upper(order);
            fill(ax, [x; flipud(x)], [lower; flipud(upper)], color, ...
                'FaceAlpha', ribbonAlpha, 'EdgeColor', 'none', ...
                'HandleVisibility', 'off');
            args = {'Color', color, 'LineStyle', lineStyle, 'LineWidth', 1.25};
            if nargin >= 8 && ~strcmp(marker, 'none')
                args = [args, {'Marker', marker, 'MarkerIndices', markerIndices, ...
                    'MarkerSize', 3.2, 'MarkerFaceColor', color, ...
                    'MarkerEdgeColor', color}]; %#ok<AGROW>
            end
            h = plot(ax, x, y, args{:});
        end

        function styleAxes(ax)
            set(ax, 'FontName', 'Times New Roman', 'FontSize', 8.2, ...
                'LineWidth', 0.72, 'TickDir', 'out', ...
                'TickLength', [0.012 0.012], 'Box', 'on', 'Layer', 'bottom', ...
                'XGrid', 'on', 'YGrid', 'on', ...
                'GridColor', [0.78 0.78 0.78], 'GridAlpha', 0.30, ...
                'MinorGridAlpha', 0.15, 'XColor', [0.15 0.15 0.15], ...
                'YColor', [0.15 0.15 0.15]);
            ax.XLabel.FontSize = 8.8;
            ax.XLabel.FontWeight = 'normal';
            ax.XLabel.Color = [0 0 0];
            ax.YLabel.FontSize = 8.8;
            ax.YLabel.FontWeight = 'normal';
            ax.YLabel.Color = [0 0 0];
            ax.YAxis.Exponent = 0;
        end

        function styleLayoutLabel(h)
            % tiledlayout labels do not inherit the child-axes typography.
            % Styling them explicitly prevents the oversized shared label
            % that otherwise dominates multi-panel figures.
            set(h, 'FontName', 'Times New Roman', 'FontSize', 8.8, ...
                'FontWeight', 'normal');
        end

        function styleLegend(lgd, fontSize)
            if nargin < 2
                fontSize = 8.0;
            end
            set(lgd, 'FontName', 'Times New Roman', 'FontSize', fontSize, ...
                'LineWidth', 0.60, 'Box', 'on', 'Color', [1 1 1], ...
                'EdgeColor', [0.38 0.38 0.38]);
            if isprop(lgd, 'ItemTokenSize')
                lgd.ItemTokenSize = [13, 8];
            end
        end

        function panelLabel(ax, label)
            text(ax, 0.00, 1.030, label, 'Units', 'normalized', ...
                'FontName', 'Times New Roman', 'FontSize', 9.6, ...
                'FontWeight', 'bold', 'Color', [0 0 0], ...
                'HorizontalAlignment', 'left', ...
                'VerticalAlignment', 'bottom', 'Clipping', 'off');
        end

        function h = curveLabel(ax, x, y, str, color, halign, dy)
            %CURVELABEL Direct end-of-curve label used in place of a legend
            % entry.  dy is a small vertical offset in data units to clear
            % the line itself.
            if nargin < 6 || isempty(halign)
                halign = 'left';
            end
            if nargin < 7
                dy = 0;
            end
            h = text(ax, x, y + dy, str, 'Color', color, ...
                'FontName', 'Times New Roman', 'FontSize', 8.0, 'FontWeight', 'normal', ...
                'HorizontalAlignment', halign, 'VerticalAlignment', 'middle', ...
                'Clipping', 'off');
        end

        function insetLabel(ax, label)
            text(ax, 0.98, 0.96, label, 'Units', 'normalized', ...
                'Interpreter', 'tex', 'FontName', 'Times New Roman', ...
                'FontSize', 8.0, 'HorizontalAlignment', 'right', ...
                'VerticalAlignment', 'top');
        end

        function exportFigure(fig, outputDir, stem)
            pdfPath = fullfile(outputDir, [stem '.pdf']);
            rawPdfPath = fullfile(outputDir, [stem '_fonted.pdf']);
            pngPath = fullfile(outputDir, [stem '.png']);
            figPath = fullfile(outputDir, [stem '.fig']);
            set(findall(fig, '-property', 'FontName'), 'FontName', 'Times New Roman');
            exportgraphics(fig, rawPdfPath, 'ContentType', 'vector', ...
                'BackgroundColor', 'white');
            % Optional local QA: retain measurable fonts and exact plotted
            % coordinates before text is converted to vector outlines.
            auditDir = getenv('BWK_FIGURE_AUDIT_DIR');
            if ~isempty(auditDir)
                if ~exist(auditDir, 'dir'); mkdir(auditDir); end
                copyfile(rawPdfPath, fullfile(auditDir, [stem '_fonted.pdf']));
                BwkPlot.auditFigure(fig, fullfile(auditDir, [stem '.json']));
            end
            exportgraphics(fig, pngPath, 'Resolution', 600, ...
                'BackgroundColor', 'white');
            savefig(fig, figPath, 'compact');
            close(fig);
            BwkPlot.outlinePdfText(rawPdfPath, pdfPath);
            delete(rawPdfPath);
        end

        function auditFigure(fig, path)
            axesHandles = findall(fig, 'Type', 'axes');
            panels = cell(numel(axesHandles), 1);
            for i = 1:numel(axesHandles)
                ax = axesHandles(i);
                panel = struct('xlim', ax.XLim, 'ylim', ax.YLim, ...
                    'xtick', ax.XTick, 'ytick', ax.YTick, ...
                    'xscale', ax.XScale, 'yscale', ax.YScale);
                lines = findall(ax, 'Type', 'line');
                panel.lines = cell(numel(lines), 1);
                for j = 1:numel(lines)
                    h = lines(j);
                    panel.lines{j} = struct('x', h.XData, 'y', h.YData, ...
                        'color', h.Color, 'marker', h.Marker, ...
                        'markerIndices', h.MarkerIndices, 'markerSize', h.MarkerSize, ...
                        'lineStyle', h.LineStyle, 'lineWidth', h.LineWidth);
                end
                patches = findall(ax, 'Type', 'patch');
                panel.bands = cell(numel(patches), 1);
                for j = 1:numel(patches)
                    h = patches(j);
                    panel.bands{j} = struct('x', h.XData, 'y', h.YData, ...
                        'faceColor', h.FaceColor, 'faceAlpha', h.FaceAlpha);
                end
                panels{i} = panel;
            end
            fid = fopen(path, 'w');
            assert(fid ~= -1, 'Could not create local figure audit.');
            cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
            fprintf(fid, '%s', jsonencode(struct('panels', {panels})));
        end

        function outlinePdfText(inputPath, outputPath)
            % Avoid CID/Identity-H fonts rejected by the AAAI author kit.
            if ispc
                candidates = {'mgs', 'gswin64c', 'gs'};
            else
                candidates = {'gs', 'mgs'};
            end
            executable = '';
            for i = 1:numel(candidates)
                [status, ~] = system(sprintf('%s -version', candidates{i}));
                if status == 0
                    executable = candidates{i};
                    break;
                end
            end
            if isempty(executable)
                error('Ghostscript/MiKTeX mgs is required to outline PDF text.');
            end
            command = sprintf([ ...
                '%s -q -dSAFER -dBATCH -dNOPAUSE -dNoOutputFonts ' ...
                '-sDEVICE=pdfwrite -dCompatibilityLevel=1.5 ' ...
                '-sOutputFile="%s" "%s"'], executable, outputPath, inputPath);
            [status, output] = system(command);
            if status ~= 0 || ~isfile(outputPath)
                error('PDF font outlining failed: %s', output);
            end
        end
    end
end
