# beat-the-slime-mould-entry
Railway network designer from population and peaks only. Deterministic, no stored places.

Practice score: 112.0 (real railway beaten in 4 of 5 practice cities; Berlin 62.3, Madrid 88.8, Vienna 108.8, Warsaw beaten on all 3 tests but capped at 150 on track length, Seoul missed)
The recipe places candidate stations on the densest population cells at least 1.4 km apart, builds a short-link mesh of at most 5 km links, and starts from a spanning tree. It then greedily adds and prunes links against one exact objective that trades track kilometres against people left over 1 km from track, peak-to-peak detour, and bridge track whose break would strand a peak.
The change that saved the most track was retuning the objective targets and pruning against them after the greedy add pass: Berlin fell from 594 km to 575 km (62.3) and Vienna from 116.7 to 108.8, both still beating the real railway on all 3 tests.
It will fail where the real railway is already very short or very redundant: a compact city like Warsaw forces far more track than the real network, and a dense city like Seoul leaves people-near and cut-off margins too thin.
