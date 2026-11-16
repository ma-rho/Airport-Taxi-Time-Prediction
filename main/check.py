# =============================================================================
# check.py
# EMS740U/P Case Study 1 - Group A7
#
# PURPOSE
# Sanity-check the output of snap.exe before running feature_extract.exe.
#
# snap.exe takes the raw cleaned flight data plus the Manchester airport map
# (man_map.txt) and works out which taxiway segments ("edges") each aircraft
# travelled along. That process is called map matching.
#
# This script answers three questions:
#   1. Did snap.exe actually produce usable output, or is it mostly empty?
#   2. How many distinct flights do we have? (we need at least 2500)
#   3. Does the structure look like we expect?
#
# IMPORTANT: snapped.csv has ONE ROW PER EDGE, not one row per flight. A single
# aircraft that crosses 19 taxiway segments produces 19 rows. So the row count
# is much larger than the flight count - that is normal, not a bug.
# =============================================================================

# pandas is the library for working with tables of data in Python.
# "as pd" gives it a short nickname so we can type pd.something instead of
# pandas.something. Using pd is the universal convention.
import pandas as pd

# read_csv() loads a CSV file from disk into a DataFrame.
# A DataFrame is pandas' table object - rows and named columns, like a
# spreadsheet you can write code against.
# The filename has no folder path, so Python looks in the SAME FOLDER that this
# script is being run from. If you get FileNotFoundError, the CSV is somewhere
# else.
df = pd.read_csv("snapped.csv")

# len() on a DataFrame returns the number of ROWS (not columns).
# print() with a comma puts a space between the two things printed.
print("rows:", len(df))

# print() with nothing inside prints a blank line. Purely to space out the
# output so it is readable in the terminal.
print()

# df.columns gives the column names as a pandas object.
# .tolist() converts that into an ordinary Python list, which prints more
# cleanly on one line.
print(df.columns.tolist())

print()

# .head() shows the first 5 rows. It is the quickest way to eyeball whether the
# data looks sensible before doing anything else with it.
print(df.head())

print()

# df["flight_id"] selects a single column. A single column is called a Series.
#
# .nunique() counts how many DISTINCT values are in that column. Because the
# same flight_id repeats once per edge, this tells us the real number of
# flights - which is the number that actually matters for the coursework.
print("unique flights:", df["flight_id"].nunique())

# Total rows divided by unique flights = average edges per flight.
# A sensible number here (we got about 19) means map matching worked. A number
# close to 1 would suggest most flights only matched a single segment, which
# would mean something had gone wrong.
print("edges per flight:", len(df) / df["flight_id"].nunique())

# =============================================================================
# WHAT WE GOT (October 2021, cleanedx_10)
#   rows:           201,888
#   unique flights: 10,733
#   edges/flight:   18.8
#
# Conclusion: map matching worked. 10,733 flights is comfortably above the
# 2,500 we need, so we can afford to drop bad rows and still have plenty.
#
# Note: while snap.exe was running, the terminal printed a lot of
# "edge_sequence []" lines, which look alarming. Those are the flights that
# FAILED to match. The ones that succeeded were written straight to the file
# without printing. So the scrolling output made things look far worse than
# they were. Always check the output file, not the console.
# =============================================================================