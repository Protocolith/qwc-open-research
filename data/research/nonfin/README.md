# Weather and climate panel

Thirty daily series, 2010-2023: Berlin, Chicago and Sydney, ten variables each. Weather data by
[Open-Meteo.com](https://open-meteo.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes made: every scalar series was rewritten as bars. `close` is the value of the day, `open` is the previous value, `high` and `low`
are their maximum and minimum, and `volume` is a constant. Collection script: `scripts/research/science/fetch_nonfin_panel.py`.
