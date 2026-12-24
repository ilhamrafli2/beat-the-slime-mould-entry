# beat-the-slime-mould-entry
Railway network designer from population and peaks only. Deterministic, no stored places.

Practice score: 93.9 (real railway beaten in 5 of 5 practice cities; Berlin 61.4, Madrid 87.4, Seoul 64.4, Vienna 106.3, Warsaw beaten on all 3 tests but capped at 150 on track length)
The recipe places candidate stations on the densest population cells at least 1.4 km apart, builds a short-link mesh of at most 6 km links, and starts from a spanning tree plus every link up to 2 km. It then greedily adds and prunes links against one exact objective that trades track kilometres against people left over 1 km from track, peak-to-peak detour, and bridge track whose break would strand a peak.
The change that saved the most track was widening the candidate mesh from 5 km to 6 km links: Seoul flipped from missed at 752 km to beaten at 708 km (64.4), and Berlin, Madrid and Vienna all got shorter too, taking the practice average from 112.0 to 93.9.
It will fail where the real railway is already very short or very redundant: a compact city like Warsaw forces far more track than the real network, and detour margins stay thin in dense cities.
