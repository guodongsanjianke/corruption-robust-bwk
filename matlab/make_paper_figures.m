function make_paper_figures()
%MAKE_PAPER_FIGURES Regenerate exactly the figures used by the manuscript.
% The performance driver runs in paper-only mode, so archived exploratory
% tables are neither loaded nor required.

make_bandit_benchmark_figures(true);
make_mechanism_overview();
disp(['Paper figures generated: large_k_corruption, mechanism_overview, ' ...
    'supp_attack_coverage, and supp_fixed_budget.']);
end
