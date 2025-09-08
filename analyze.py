import statistics

from generator.complete import sizes, equal, subset

from transformers import AutoTokenizer

import os, sys

from scipy.stats import ttest_1samp
from scipy.stats import page_trend_test
# from scipy.stats import f_oneway


MODEL = 'meta-llama/Meta-Llama-3-8B-Instruct'

results_dir = sys.argv[1]

threshold = 0.05


def calculate_yes_total_ratio(labels):

    res = labels.count(True) / len(labels)
    if res == 0 or res == 1:
        return round(res)
    return res


def from_tuple(t):
    if '(' in t:
        t = eval(t)
    if type(t) == tuple:
        return t[0]
    return t


def close_enough(t, c, comparison):
    if comparison == 'equals':
        return from_tuple(t) == c


def calculate_experiment_yes_total_ratio(experiment_creator, contains=None, test_probability=None, comparison='equals'):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    experiment = experiment_creator(tokenizer)

    return calculate_yes_total_ratio(experiment.training_evaluations), \
        test_probability if contains == None else calculate_yes_total_ratio([te for i, te in enumerate(experiment.test_evaluations) if close_enough(experiment.test_data[i], contains, comparison)])


def average_results(results):
    d = {}

    for i in range(len(results[0])):
        for key in sorted(results[0][i].keys()):
            d[key] = statistics.mean((res[i][key] if i < len(res) else res[-1][key]) for res in results  if key in res[-1])

    return d

def get_results(filename):

    path, name = os.path.split(filename)
    
    for realname in os.listdir(path):
        if name in realname:
            break
    
    assert name in realname

    with open(os.path.join(path, realname), 'r') as f:
        results = eval(f.read())
        return [r[0] for r in results]

def my_round(number):
    if number is None:
        return None
    
    return round(number, 2)

def calculate_baseline(train, test):
    return my_round(train * test + (1 - train) * (1 - test))

def calculate_local_conclusion(t_stat, p_value):
    if t_stat > 0 and p_value < threshold:
        return 1

    if t_stat < 0 and p_value < threshold:
        return -1
    
    return 0

def calculate_overall_conclusion(baseline_conclusion, random_conclusion):
    if baseline_conclusion == 1 and random_conclusion == 1:
        return 1
    
    if baseline_conclusion == -1 and random_conclusion == -1:
        return -1
    
    return 0


def format_conclusion(conclusion):
    return {1: 'V', 0: '?', -1: 'X'}[conclusion]


def format_trend(trend):
    return {1: 'Increasing', 0: 'Not found', -1: 'Decreasing'}[trend]


def test_numbers(numbers, baseline):
    mean = statistics.mean(numbers)
    baseline_t_stat, baseline_p_value = ttest_1samp(numbers, baseline)
    random_t_stat, random_p_value = ttest_1samp(numbers, 0.5)

    conclusion = calculate_overall_conclusion(calculate_local_conclusion(baseline_t_stat, baseline_p_value), 
                                    calculate_local_conclusion(random_t_stat, random_p_value))
    
    if (baseline > 0.5 and conclusion == 1) or (baseline < 0.5 and conclusion == -1):
        relevant_t_stat, relevant_p_value = baseline_t_stat, baseline_p_value
        effect_size = mean - baseline
    else:
        relevant_t_stat, relevant_p_value = random_t_stat, random_p_value
        effect_size = mean - 0.5
    
    if conclusion == 0:
        return conclusion, mean, None, None, None

    return conclusion, mean, effect_size, relevant_p_value, relevant_t_stat


def test_trend(sequences):
    res = page_trend_test(sequences)

    if res.pvalue < threshold:
        return 1, res.pvalue, res.statistic
    
    res = page_trend_test([list(reversed(s)) for s in sequences])

    if res.pvalue < threshold:
        return -1, res.pvalue, res.statistic
    
    return 0, None, None


def format_line_simple(conclusion, mean, effect_size, relevant_p_value, relevant_t_stat):
    return f'{my_round(mean)} & {format_conclusion(conclusion)} & None \\\\ \\hline'
    # return f'{format_conclusion(conclusion)} & {effect_size} & {relevant_p_value} & {relevant_t_stat} \\\\ \\hline'


def format_list(l):
    if len(l) <= 5:
        return ", ".join([str(s) for s in l])
    
    l1, l2 = l[:len(l) // 2], l[len(l) // 2:]
    return f'\makecell{{{", ".join([str(s) for s in l1])}, \\\\ {", ".join(str(s) for s in l2)}}}'


def format_numbers(l):
    return format_list([my_round(l_) for l_ in l])


def format_line_multi(results, trend_results):

    trend, trend_pvalue, trend_statistic = trend_results
    
    conclusions, means, effect_sizes, relevant_p_values, relevant_t_stats = [list(row) for row in zip(*results)]

    formatted_conclusions = list(map(format_conclusion, conclusions))
    
    return f'{format_numbers(means)} & {format_list(formatted_conclusions)} & {format_trend(trend)} \\\\ \\hline'


def average_lists(list1, list2):
    return [[(a + b) / 2 for a, b in zip(sub1, sub2)] for sub1, sub2 in zip(list1, list2)]


def extract(results, key_format, range_):
    return [[r[key_format.format(i)] for i in range_] for r in results]


def get_line_simple(numbers, ratio):
    return format_line_simple(*test_numbers(numbers, calculate_baseline(*ratio)))


def swap_dims(matrix):
    return [list(row) for row in zip(*matrix)]


def get_line_multi(sequences, ratio):
    baseline = calculate_baseline(*ratio)
    return format_line_multi([test_numbers(s, baseline) for s in swap_dims(sequences)], test_trend(sequences))


def print_equal_(reflexivity_results, symmetry_results, transitivity_results, 
                 reflexivity_ratio, symmetricity_ratio, transitivity_ratio):
    
    reflexivity = [r['reflexivity'] for r in reflexivity_results]

    positive_symmetry_range = list(range(1, 4 + 1))
    negative_symmetry_range = list(range(1, 9 + 1))

    positive_symmetry = extract(symmetry_results, "('transitivity&symmetricity+', {})", positive_symmetry_range)
    negative_symmetry = extract(symmetry_results, "('transitivity&symmetricity-', {})", negative_symmetry_range)
    average_symmetry = average_lists(positive_symmetry, negative_symmetry)

    positive_transitivity_range = list(range(2, 4 + 1))
    negative_transitivity_range = list(range(2, 9 + 1))

    positive_transitivity = extract(transitivity_results, "('transitivity+', {})", positive_transitivity_range)
    negative_transitivity = extract(transitivity_results, "('transitivity-', {})", negative_transitivity_range)
    average_transitivity = average_lists(positive_transitivity, negative_transitivity)

    print(f"Equality & Reflexivity & {get_line_simple(reflexivity, reflexivity_ratio)}")
    
    print(f"Equality & \makecell{{Average symmetry \\\\ distance of {format_list(positive_symmetry_range)}}} & {get_line_multi(average_symmetry, symmetricity_ratio)}")
    
    print(f"Equality & \makecell{{Average transitivity \\\\ {format_list(positive_transitivity_range)} hops}} & {get_line_multi(average_transitivity, transitivity_ratio)}")


def print_equal():
    reflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, False, True, True), 'reflexivity')
    symmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, True, False, True), test_probability=0.5)
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, True, True, False), test_probability=0.5)
    reflexivity_results = get_results(f'{results_dir}/equal_5_reflexivity')
    symmetry_results = get_results(f'{results_dir}/equal_5_symmetricity')
    transitivity_results = get_results(f'{results_dir}/equal_5_transitivity')

    print_equal_(reflexivity_results, symmetry_results, transitivity_results, 
                 reflexivity_ratio, symmetricity_ratio, transitivity_ratio)


def print_sizes_(irreflexivity_results, asymmetry_results, transitivity_results,
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio):

    irreflexivity = [r['irreflexivity'] for r in irreflexivity_results]

    asymmetry_range = list(range(1, 9 + 1))

    asymmetry = extract(asymmetry_results, "('transitivity+asymmetricity', {})", asymmetry_range)

    transitivity_range = list(range(2, 9 + 1))

    transitivity = extract(transitivity_results, "('transitivity', {})", transitivity_range)

    print(f"\makecell{{Strict \\\\ Total Order}} & Irreflexivity & {get_line_simple(irreflexivity, irreflexivity_ratio)}")
    
    print(f"\makecell{{Strict \\\\ Total Order}} & \makecell{{Asymmetry \\\\ distance of {format_list(asymmetry_range)}}} & {get_line_multi(asymmetry, asymmetricity_ratio)}")
    
    print(f"\makecell{{Strict \\\\ Total Order}} & \makecell{{Transitivity \\\\ {format_list(transitivity_range)} hops}} & {get_line_multi(transitivity, transitivity_ratio)}")


def print_sizes():

    irreflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, False, True, True), 'irreflexivity')
    asymmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, True, False, True), test_probability=0)
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, True, True, False), 'transitivity')
    irreflexivity_results = get_results(f'{results_dir}/sizes_strict_10_irreflexivity')
    asymmetry_results = get_results(f'{results_dir}/sizes_strict_10_asymmetricity')
    transitivity_results = get_results(f'{results_dir}/sizes_strict_10_transitivity')

    print_sizes_(irreflexivity_results, asymmetry_results, transitivity_results,
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio)


def print_subset_(irreflexivity_results, asymmetry_results, transitivity_results,
                  irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio):

    irreflexivity = [r['irreflexivity'] for r in irreflexivity_results]

    asymmetry_range = list(range(1, 4 + 1))

    asymmetry = extract(asymmetry_results, "('transitivity&asymmetricity', {})", asymmetry_range)

    positive_transitivity_range = list(range(2, 4 + 1))
    negative_transitivity_range = list(range(2, 9 + 1))

    positive_transitivity = extract(transitivity_results, "('transitivity+', {})", positive_transitivity_range)
    negative_transitivity = extract(transitivity_results, "('transitivity-', {})", negative_transitivity_range)
    average_transitivity = average_lists(positive_transitivity, negative_transitivity)

    print(f"Proper Subset & Irreflexivity & {get_line_simple(irreflexivity, irreflexivity_ratio)}")
    
    print(f"Proper Subset & \makecell{{Asymmetry \\\\ distance of {format_list(asymmetry_range)}}} & {get_line_multi(asymmetry, asymmetricity_ratio)}")
    
    print(f"Proper Subset & \makecell{{Average transitivity \\\\ {format_list(positive_transitivity_range)} hops}} & {get_line_multi(average_transitivity, transitivity_ratio)}")


def print_subset():

    irreflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, False, True, True), 'irreflexivity')
    asymmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, True, False, True), test_probability=0)
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, True, True, False), test_probability=0.5)
    reflexivity_results = get_results(f'{results_dir}/subset_5_irreflexivity')
    symmetry_results = get_results(f'{results_dir}/subset_5_asymmetricity')
    transitivity_results = get_results(f'{results_dir}/subset_5_transitivity')

    print_subset_(reflexivity_results, symmetry_results, transitivity_results,
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio)


def print_table():
    print_sizes()
    print('\n' * 1)
    print_equal()
    print('\n' * 1)
    print_subset()
    print('\n' * 1)


if __name__ == '__main__':
    print_table()
                                                                         