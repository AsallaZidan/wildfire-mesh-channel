# wildfire-mesh-channel

Code for the article "From Unit Discs to Fading Forests: A Physics-Grounded Channel Model for Wildfire Mesh Sensing and Its Impact on Last-Gasp Delivery" by Asala Sami Zidan (An-Najah National University).

This repository is a fork of a fire-front mesh simulator (Korean Embedded SW Contest). I added a forest- and wind-aware radio channel to it. The original code and its GPL-3.0 licence are kept.


## 1. What the project is

The simulator models wireless sensors in a forest during a wildfire. The sensors send their messages hop by hop to a sink. When a sensor is about to burn, it sends a last message, and the sink uses these messages to follow the fire.

In the original simulator, two sensors could talk whenever they were less than 18 m apart. Trees and wind had no effect on the radio.

I added a radio model that takes trees, trunks, leaves and wind into account. Then I measured how much this changes the network and the number of messages that reach the sink.


## 2. What I implemented

My radio model decides each link in four steps:

1. Forest: random trees are placed around the sensors. Each tree has a trunk and a crown of leaves.
2. Signal loss: the signal gets weaker with distance, with every metre of leaves it passes through, and with every trunk it hits.
3. Wind: when there is wind, links that pass through leaves become unstable. Their signal goes up and down over time.
4. Packet arrival: the signal strength is turned into the chance that a packet arrives. A link exists if at least 90% of packets arrive.

The model can also use link data from Sionna RT (a ray-tracing tool). I used this to compare my model with ray tracing.


## 3. Files I changed

Only three files in code/sim/ were changed:

- channel.py: new file with the radio model.
- config.py: new settings, such as the number of trees and the wind fading. By default they are off.
- network.py: three small additions that connect the radio model to the network.

The other parts of the simulator were not changed: the fire model, the last messages, the checking of silent sensors, the fire estimation and the routing.


## 4. How I checked it

- With the default settings, my code gives exactly the same results as the original code (48 test cases, 0 differences).
- With no trees, my model gives the same links as the original 18 m rule.
- With no leaves, the wind has no effect on the radio, as expected.


## 5. How to run it

Open the project/ folder. Install Python 3.10 or newer, then:

    pip install numpy scipy pandas matplotlib
    cd code

Run the commands below from the code folder:

    python3 -I experiments/regress.py <original project folder>
    python3 -I experiments/run_study.py results/study_raw.csv
    python3 -I experiments/analyze.py results/study_raw.csv results/
    python3 -I experiments/sensitivity.py results/sens_raw.csv
    python3 -I experiments/analyze_sens.py results/sens_raw.csv sens_table.tex
    python3 -I experiments/extra.py results/abl_raw.csv results/g8_raw.csv
    python3 -I experiments/sionna_compare.py results/sionna_raw.csv ../sionna_matrices
    python3 -I experiments/r1_correlated.py results/r1
    python3 -I experiments/r1_g8_extend.py results/r1
    python3 -I experiments/analyze_r1.py results/r1 results/study_raw.csv results/r1/etx.csv results/r1/g8full.csv
    python3 -I experiments/analyze_r1_counts.py results/r1 results/study_raw.csv results/r1/g8full.csv

What each command does:

- regress.py: compares my code with the original code. It should print "cases 48 different 0".
- run_study.py: the main experiment, 1,600 simulations (about 10 minutes).
- analyze.py: calculates the averages and statistics of the main experiment.
- sensitivity.py and analyze_sens.py: test how much the results change when the assumed settings change (1,080 simulations).
- extra.py: tests trunks only and leaves only, and a larger 8x8 grid (560 simulations).
- demo.py: short live demo and the figures of the article, made from the saved results.
- sionna_compare.py: compares my model with the Sionna RT data (2,160 simulations, about 5 minutes).
- r1_correlated.py, r1_g8_extend.py, analyze_r1.py, analyze_r1_counts.py: links that share a tree crown fade together (correlated fading), compared with independent fading, on the main grids and on the 8x8 grid with 60 seeds. The analysis plan for the 8x8 runs is in results/r1/PREREGISTRATION.md.

Quick demo (a few seconds, from the code folder):

    python demo.py run --canopy dense --wind w40_fire+radio    one simulation
    python demo.py compare                                     open, sparse, medium and dense side by side
    python demo.py scene                                       picture of the forest, nodes and links
    python demo.py plot rq2                                    a figure from the saved results (also rq1, prr, sens, ablation)

Figures from demo.py are saved in code/figures_out/. Add --show to open them in a window.

The results of all simulations are already saved in code/results/. Every run uses fixed random seeds, so running a command again gives the same numbers.



## 6. Main results

- A dense forest removes about half of the links. Even without wind, the share of messages that reach the sink drops from 96.0% to 88.2%.
- Wind on the radio makes it worse, and more so in a denser forest: up to 13.1 more points lost.
- Worst case (dense forest, wind 40 km/h): 32.1% of messages arrive, compared with 60.8% in an open field. Some sensors are wrongly thought to have burnt, because their link faded.
- The result that the forest makes delivery worse holds for every value of the assumed settings.
- Sionna RT removes 18% of the links but does not change delivery. My model with a similar number of links lowers delivery by 4.7 points. So which links are lost matters, not only how many.


## 7. Limitations

- The forest is generated by the computer, not measured in a real forest.
- Some wind settings are assumed values.
- The default routing is hop count. ETX routing is an option, and it is given the exact long-run uptime of every link, which a real network would have to estimate.


## 8. Folders

- code/sim/: the simulator
- code/experiments/: the experiment scripts
- code/results/: the saved results
- sionna_matrices/: the Sionna RT link data
- figures_3d/: Sionna RT pictures
- LICENSE: GPL-3.0, the licence of the original project
