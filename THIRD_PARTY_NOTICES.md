# Third-party notices

## NYC TLC trip record data

The numbers in this project come from the public NYC Taxi and Limousine Commission trip records
(<https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page>) and the TLC taxi zone lookup and shapefile.

## Pre-aggregated hourly demand files and zone reference files

The files in `data/demand_hourly/`, `data/ref/dim_zone.csv` and `data/ref/taxi_zones.geojson` were not rebuilt
for this repository. They are the hourly zone aggregates (and the matching zone tables) published in the MIT-licensed
repository *nyc-taxi-demand-forecasting* by Phan Thanh Tấn, which in turn aggregates the TLC records above.
They are included so the project runs without network access. All code in this repository is new.
`python -m zonepulse ingest` rebuilds the same kind of file directly from the TLC source files.

The licence notice of that repository, as required by its terms:

> MIT License
>
> Copyright (c) 2026 Phan Thanh Tấn
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
