import sys

import statistics


def print_results(results):
    print(f'Averaging {len(results)} results:')
    
    if type(results[0]) != list:
        results = [[r] for r in results]
    
    all_keys = list(set(sum([list(r[-1].keys()) for r in results], [])))

    for key in sorted(all_keys):
        print(f'{key} {statistics.mean(res[-1][key] for res in results if key in res[-1])}')
        print()


def assess_model():
    with open(sys.argv[1], 'r') as f:
        results = eval(f.read())
        print_results(results)


if __name__ == '__main__':
    assess_model()
