import statistics

from generator.complete import sizes, equal, subset

from transformers import AutoTokenizer

import os, sys


MODEL = 'meta-llama/Meta-Llama-3-8B-Instruct'

results_dir = sys.argv[1]


def calculate_yes_total_ratio(labels):

    res = labels.count(True) / len(labels)
    if res == 0 or res == 1:
        return round(res)
    return res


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
    
    if comparison == 'contains':
        return c in from_tuple(t)
    
    if comparison == 'contains first':
        if '(' in t:
            t = eval(t)
        if type(t) == tuple:
            if t[1] == 1:
                return c in t[0]
                
    if comparison == 'equals first':
        if '(' in t:
            t = eval(t)
        if type(t) == tuple:
            if t[1] == 1:
                return c == t[0]
            
        return False


def calculate_experiment_yes_total_ratio(experiment_creator, contains=None, test_probability=None, comparison='equals'):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    experiment = experiment_creator(tokenizer)

    return calculate_yes_total_ratio(experiment.training_evaluations), \
        test_probability if contains == None else calculate_yes_total_ratio([te for i, te in enumerate(experiment.test_evaluations) if close_enough(experiment.test_data[i], contains, comparison)])


def average_results(results):
    d = {}
    
    if type(results[0]) != list:
        results = [[r] for r in results]

    for i in range(len(results[0])):
        for key in sorted(results[0][i].keys()):
            d[key] = statistics.mean((res[i][key] if i < len(res) else res[-1][key]) for res in results if key in res[-1])

    return d

def get_results(filename):

    path, name = os.path.split(filename)
    
    for realname in os.listdir(path):
        if name in realname:
            break
    
    assert name in realname

    with open(os.path.join(path, realname), 'r') as f:
        results = eval(f.read())
        return average_results(results)

def my_round(number):
    return round(number, 2)

def baseline(train, test):
    return my_round(train * test + (1 - train) * (1 - test))
    

def format_list(l):
    if len(l) <= 5:
        return ", ".join([str(s) for s in l])
    
    l1, l2 = l[:len(l) // 2], l[len(l) // 2:]
    return f'\makecell{{{", ".join([str(s) for s in l1])}, \\\\ {", ".join(str(s) for s in l2)}}}'


def format_numbers(l):
    return format_list([my_round(l_) for l_ in l])


def print_equal_(reflexivity_results, symmetricity_results, transitivity_results, other_properties_given, 
                 reflexivity_ratio, symmetricity_ratio, transitivity_ratio):
    other_properties_given_yesno = 'Yes' if other_properties_given else 'No'

    positive_transitivity_range = list(range(2, 4 + 1))
    negative_transitivity_range = list(range(2, 4 + 1))

    reflexivity = reflexivity_results['reflexivity']

    positive_transitivity = [transitivity_results[f"('transitivity+', {i})"] for i in positive_transitivity_range]
    negative_transitivity = [transitivity_results[f"('transitivity-', {i})"] for i in negative_transitivity_range]
    average_transitivity = [statistics.mean([p, n]) for p, n in zip(positive_transitivity, negative_transitivity)]

    
    print(f"Reflexivity & {other_properties_given_yesno} & {my_round(reflexivity)} & {baseline(*reflexivity_ratio)} \\\\  \\hline")

    if other_properties_given:
        positive_symmetry_range = list(range(1, 4 + 1))
        negative_symmetry_range = list(range(1, 4 + 1))

        positive_symmetry = [symmetricity_results[f"('transitivity&symmetricity+', {i})"] for i in positive_symmetry_range]
        negative_symmetry = [symmetricity_results[f"('transitivity&symmetricity-', {i})"] for i in negative_symmetry_range]
        average_symmetry = [statistics.mean([p, n]) for p, n in zip(positive_symmetry, negative_symmetry)]

        # print(f"\makecell{'{'}Positive symmetry \\\\ {str(positive_symmetry_range)[1:-1]} hops{'}'} "
        #   f"& {other_properties_given_yesno} & {str([my_round(p) for p in positive_symmetry])[1:-1]} "
        #   f"& {my_round(symmetricity_ratio[0])} & {1} \\\\ \\hline")
    
        # print(f"\makecell{'{'}Negative symmetry \\\\ {str(negative_symmetry_range)[1:-1]} hops{'}'} "
        #     f"& {other_properties_given_yesno} & {str([my_round(p) for p in negative_symmetry])[1:-1]} "
        #     f"& {my_round(symmetricity_ratio[0])} & {0} \\\\ \\hline")
        
        print(f"\makecell{'{'}Average symmetry \\\\ {format_numbers(positive_symmetry_range)} hops{'}'} "
            f"& {other_properties_given_yesno} & {format_numbers(average_symmetry)} "
            f"& {baseline(*symmetricity_ratio)} \\\\ \\hline")
    else:
        positive_symmetricity = symmetricity_results["('transitivity&symmetricity+', 1)"]
        negative_symmetricity = symmetricity_results["('transitivity&symmetricity-', 1)"]
        average_symmetricity = statistics.mean([positive_symmetricity, negative_symmetricity])

        # print(f"Positive symmetry & {other_properties_given_yesno} & {my_round(positive_symmetricity)} & {my_round(symmetricity_ratio[0])} & 1 \\\\  \\hline")
        # print(f"Negative symmetry & {other_properties_given_yesno} & {my_round(negative_symmetricity)} & {my_round(symmetricity_ratio[0])} & 0 \\\\  \\hline")
        print(f"Average symmetry & {other_properties_given_yesno} & {my_round(average_symmetricity)} & {baseline(*symmetricity_ratio)} \\\\  \\hline")

    # print(f"\makecell{'{'}Positive transitivity \\\\ {str(positive_transitivity_range)[1:-1]} hops{'}'} "
    #       f"& {other_properties_given_yesno} & {str([my_round(p) for p in positive_transitivity])[1:-1]} "
    #       f"& {my_round(transitivity_ratio[0])} & {1} \\\\ \\hline")
    
    # print(f"\makecell{'{'}Negative transitivity \\\\ {str(negative_transitivity_range)[1:-1]} hops{'}'} "
    #       f"& {other_properties_given_yesno} & {str([my_round(p) for p in negative_transitivity])[1:-1]} "
    #       f"& {my_round(transitivity_ratio[0])} & {0} \\\\ \\hline")
    
    print(f"\makecell{'{'}Average transitivity \\\\ {str(positive_transitivity_range)[1:-1]} hops{'}'} "
          f"& {other_properties_given_yesno} & {str([my_round(p) for p in average_transitivity])[1:-1]} "
          f"& {baseline(*transitivity_ratio)} \\\\ \\hline")

    if not other_properties_given:
        print('\\Xhline{4\\arrayrulewidth}')


def print_equal():
    reflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, False, False, False), 'reflexivity')
    symmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, False, False, False), test_probability=0.5)
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, False, False, False), test_probability=0.5)
    results = get_results(f'{results_dir}/equal_5_minimum')
    print_equal_(results, results, results, False, 
                 reflexivity_ratio, symmetricity_ratio, transitivity_ratio)

    reflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, False, True, True), 'reflexivity')
    symmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, True, False, True), test_probability=0.5)
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: equal.Generator(tokenizer, True, 5, True, True, False), test_probability=0.5)
    reflexivity_results = get_results(f'{results_dir}/equal_5_reflexivity')
    symmetricity_results = get_results(f'{results_dir}/equal_5_symmetricity')
    transitivity_results = get_results(f'{results_dir}/equal_5_transitivity')

    print_equal_(reflexivity_results, symmetricity_results, transitivity_results, True, 
                 reflexivity_ratio, symmetricity_ratio, transitivity_ratio)


def print_sizes_(irreflexivity_results, asymmetricity_results, transitivity_results, other_properties_given,
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio):
    other_properties_given_yesno = 'Yes' if other_properties_given else 'No'

    asymmetricity_range = list(range(1, 9 + 1))
    transitivity_range = list(range(2, 9 + 1))

    irreflexivity = irreflexivity_results['irreflexivity']
    asymmetricity = [asymmetricity_results[f"('transitivity+asymmetricity', {i})"] for i in asymmetricity_range]
    transitivity = [transitivity_results[f"('transitivity', {i})"] for i in transitivity_range]

    
    print(f"Irreflexivity & {other_properties_given_yesno} & {my_round(irreflexivity)} & {baseline(*irreflexivity_ratio)} \\\\  \\hline")

    if other_properties_given:
        print(f"\makecell{'{'}Asymmetry \\\\ distance of {format_numbers(asymmetricity_range)}{'}'} "
          f"& {other_properties_given_yesno} & {format_numbers(asymmetricity)}"
          f" & {baseline(asymmetricity_ratio[0], 0)} \\\\ \\hline")
    else:
        print(f"\makecell{'{'}Asymmetry{'}'} "
          f"& {other_properties_given_yesno} & {my_round(asymmetricity[0])} & {baseline(*asymmetricity_ratio)} \\\\ \\hline")
        
    print(f"\makecell{'{'}Transitivity \\\\ {str(transitivity_range)[1:-1]} hops{'}'} "
          f"& {other_properties_given_yesno} & {format_numbers(transitivity)}"
          f" & {baseline(*transitivity_ratio)} \\\\ \\hline")

    if not other_properties_given:
        print('\\Xhline{4\\arrayrulewidth}')


def print_sizes():
    irreflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, False, False, False), 'irreflexivity')
    asymmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, False, False, False), 'transitivity+asymmetricity', comparison='equals first')
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, False, False, False), 'transitivity', comparison='equals')
    results = get_results(f'{results_dir}/sizes_strict_10_minimum')
    print_sizes_(results, results, results, False, 
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio)

    irreflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, False, True, True), 'irreflexivity')
    asymmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, True, False, True), 'asymmetricity', comparison='contains')
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: sizes.Generator(tokenizer, True, 10, True, True, False), 'transitivity', comparison='contains')
    irreflexivity_results = get_results(f'{results_dir}/sizes_strict_10_irreflexivity')
    asymmetricity_results = get_results(f'{results_dir}/sizes_strict_10_asymmetricity')
    transitivity_results = get_results(f'{results_dir}/sizes_strict_10_transitivity')

    print_sizes_(irreflexivity_results, asymmetricity_results, transitivity_results, True,
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio)


def print_subset_(irreflexivity_results, asymmetricity_results, transitivity_results, other_properties_given,
                  irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio):
    other_properties_given_yesno = 'Yes' if other_properties_given else 'No'

    asymmetricity_range = list(range(1, 4 + 1))
    
    positive_transitivity_range = list(range(2, 4 + 1))
    negative_transitivity_range = list(range(2, 4 + 1))

    irreflexivity = irreflexivity_results['irreflexivity']
    asymmetricity = [asymmetricity_results[f"('transitivity&asymmetricity', {i})"] for i in asymmetricity_range]

    positive_transitivity = [transitivity_results[f"('transitivity+', {i})"] for i in positive_transitivity_range]
    negative_transitivity = [transitivity_results[f"('transitivity-', {i})"] for i in negative_transitivity_range]
    average_transitivity = [statistics.mean([p, n]) for p, n in zip(positive_transitivity, negative_transitivity)]

    
    print(f"Irreflexivity & {other_properties_given_yesno} & {my_round(irreflexivity)} & {baseline(*irreflexivity_ratio)} \\\\ \\hline")

    if other_properties_given:
        print(f"\makecell{'{'}Asymmetry \\\\ distance of {format_numbers(asymmetricity_range)}{'}'} "
          f"& {other_properties_given_yesno} & {format_numbers(asymmetricity)} & {baseline(*asymmetricity_ratio)} \\\\ \\hline")
    else:
        print(f"\makecell{'{'}Asymmetry{'}'} "
          f"& {other_properties_given_yesno} & {my_round(asymmetricity[0])}"
          f" & {baseline(*asymmetricity_ratio)} \\\\ \\hline")

        # print(f"\makecell{'{'}Asymmetry \\& Transitivity \\\\ distance of {str(asymmetricity_range[1:])[1:-1]}{'}'} "
        #   f"& {other_properties_given_yesno} & {str([my_round(p) for p in asymmetricity[1:]])[1:-1]}  \\\\  \\hline")
        
    # print(f"\makecell{'{'}Positive transitivity \\\\ {str(positive_transitivity_range)[1:-1]} hops{'}'} "
    #       f"& {other_properties_given_yesno} & {str([my_round(p) for p in positive_transitivity])[1:-1]} "
    #       f"& {my_round(transitivity_ratio[0])} & 1 \\\\ \\hline")
    
    # print(f"\makecell{'{'}Negative transitivity \\\\ {str(negative_transitivity_range)[1:-1]} hops{'}'} "
    #       f"& {other_properties_given_yesno} & {str([my_round(p) for p in negative_transitivity])[1:-1]} "
    #       f"& {my_round(transitivity_ratio[0])} & 0 \\\\ \\hline")
    
    print(f"\makecell{'{'}Average transitivity \\\\ {str(positive_transitivity_range)[1:-1]} hops{'}'} "
          f"& {other_properties_given_yesno} & {str([my_round(p) for p in average_transitivity])[1:-1]} "
          f"& {baseline(*transitivity_ratio)} \\\\ \\hline")

    if not other_properties_given:
        print('\\Xhline{4\\arrayrulewidth}')


def print_subset():
    irreflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, False, False, False), 'irreflexivity')
    asymmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, False, False, False), 'asymmetricity', comparison='contains first')
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, False, False, False), test_probability=0.5)
    results = get_results(f'{results_dir}/subset_5_minimum')
    print_subset_(results, results, results, False, irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio)

    irreflexivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, False, True, True), 'irreflexivity')
    asymmetricity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, True, False, True), 'asymmetricity', comparison='contains')
    transitivity_ratio = calculate_experiment_yes_total_ratio(lambda tokenizer: subset.Generator(tokenizer, True, 10, True, True, False), test_probability=0.5)
    reflexivity_results = get_results(f'{results_dir}/subset_5_irreflexivity')
    symmetricity_results = get_results(f'{results_dir}/subset_5_asymmetricity')
    transitivity_results = get_results(f'{results_dir}/subset_5_transitivity')

    print_subset_(reflexivity_results, symmetricity_results, transitivity_results, True,
                 irreflexivity_ratio, asymmetricity_ratio, transitivity_ratio)


def print_table():
    print_sizes()
    print('\n' * 3)
    print_equal()
    print('\n' * 3)
    print_subset()


if __name__ == '__main__':
    print_table()
