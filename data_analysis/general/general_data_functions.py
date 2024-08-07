import pandas as pd
import os
from scipy import optimize

def read_data(filepath, filename, title_line = 0, data_line = 1, dialect=None):
    """
    Read data from filepath and filename, provide title line number (default 0) and data line number (default 1)
    """
    rn = os.path.join(filepath, filename)
    if dialect is None:
        dialect = '\t'
    raw_data = {}
    line_infos = []
    line_num = 0
    with open(rn, 'r') as rf:
        line = rf.readline()
        while line:
            if line_num == title_line:
                line_infos = line.split(dialect)
                line_infos = [line_info.strip(' ').strip('\n') for line_info in line_infos]
                try:
                    line_infos = line_infos.remove('\n')
                    line_infos = line_infos.remove('')
                except ValueError:
                    pass
                for line_info in line_infos:
                    raw_data[line_info] = []
                #print(line_infos)
            elif line_num >= data_line:
                line_contents = line.split(dialect)
                #print(line_num, line)
                try:
                    line_contents = line_contents.remove('\n')
                    line_contents = line_contents.remove('')
                except ValueError:
                    pass
                for idx, line_content in enumerate(line_contents):
                    raw_data[line_infos[idx]].append(float(line_content))
            line = rf.readline()
            line_num += 1
    raw_data = pd.DataFrame(raw_data)
    return raw_data

def f(x, a, b):
    return b*x+a

def linear_fit(x, y):
    a, b = optimize.curve_fit(f, x, y)[0]
    return a, b