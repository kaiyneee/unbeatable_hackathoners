FROM python:3.12.14-slim-bookworm
RUN sed -i s,http://,https://,g /etc/apt/sources.list.d/debian.sources && apt-get -o Acquire::Retries=1 -o Acquire::https::Timeout=20 update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/official-requirements.txt
# Preserve every organizer pin used by the actual runtime, including joblib,
# threadpoolctl and pydantic. Unused AutoML/torch stacks are not part of this
# diagnostic image; the preflight reports their absence explicitly.
RUN python -c "from pathlib import Path; omitted={'polars','pyarrow','imbalanced-learn','category-encoders','feature-engine','statsmodels','optuna','torch','autogluon.tabular','lightautoml','flaml','langchain','langchain-openai','langgraph'}; rows=[s for line in Path('/tmp/official-requirements.txt').read_text().splitlines() if (s:=line.strip()) and not s.startswith('#') and s.split('==')[0].split('[')[0] not in omitted]; Path('/tmp/runtime-requirements.txt').write_text(chr(10).join(rows)+chr(10))"
RUN python -m pip install --no-cache-dir -r /tmp/runtime-requirements.txt pytest==8.3.5
WORKDIR /task
