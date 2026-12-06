import time
from statistics import mean, median, variance

from agents.student_agent import THEM, TIME_MARGIN, US, board_masks, init_luts
from agents.student_agent import negascout_ids, sorted_pairs, successors
from constants import STEP_TIME_LIMIT


def main():
    init_luts()
    benchmark("successors", lambda s, o: len(sorted_pairs(successors(s, o, US))))
    benchmark_depths()


def benchmark_depths():
    budget = STEP_TIME_LIMIT - TIME_MARGIN
    position_depths = []
    for obstacle_i, bundle in TEST_STATES:
        for case, state in enumerate(bundle, start=1):
            masks = board_masks(state, US) + board_masks(state, THEM)
            if any(mask & (1 << obstacle_i) for mask in masks):
                raise ValueError(f"Case {case} has a piece on obstacle {obstacle_i}")
            pieces = sum(mask.bit_count() for mask in masks)

            depths = []
            for _ in range(3):
                deadline = time.perf_counter() + budget
                _, _, depth = negascout_ids(deadline, state, obstacle_i)
                depths.append(depth)

            median_depth = median(depths)
            position_depths.append(median_depth)
            print(f"Obstacle {obstacle_i}, case {case}, pieces {pieces}, depths {depths}")
    print(f"Mean depth: {mean(position_depths):.2f} plies")
    print(f"Sample variance: {variance(position_depths):.2f} plies squared")


def benchmark(name: str, f):
    count = 0

    start = time.perf_counter()
    for obstacle_i, bundle in TEST_STATES:
        for state in bundle:
            count += f(state, obstacle_i)
    duration = time.perf_counter() - start

    print(f"{count / duration:.2f} {name}/s")


TEST_STATES_1 = [
    321922405229159312986342220967706624,
    238850726095002983843097404373991424,
    233658429236468746505944035867230208,
    150906198053569931175113350981877760,
    145713901195039825912784249321168896,
    62637785283782697969871156498472960,
    62652997090985436718187716332822528,
    62652442493847836867758590827503616,
    62976961047506263594537417521045504,
    42207773618202656358592473926280192,
    21438586338805850755141098826441728,
    21438587422003385128722940530074624,
    21420840313600189917101985613554688,
    21420842784644565209404018452931584,
    21421397381782165059775694475699200,
    21441045966085702615498893383771136,
]

TEST_STATES_5 = [
    321922405229159312986342220967706624,
    316730108370624503800069790906712064,
    233815617910896475102469862381846528,
    213046430554128417039182743642046464,
    207854133695593884557431526758875136,
    207691953646927185457251642402471936,
    207712156828368322863056521133099008,
    124797666368640294168834257977411584,
    124777463187199156762745722426689536,
    41705784053042827623863767997155328,
    20936596773646022020132842065955840,
    20936636232984774241629156015148032,
    20936596623739220387918815812455424,
    20936596621321368748759917617286144,
    21585554500475707937988638245194752,
    21580800810724852077733025574882304,
]

TEST_STATES = {
    1: TEST_STATES_1,
    5: TEST_STATES_5
}.items()

if __name__ == "__main__":
    main()
