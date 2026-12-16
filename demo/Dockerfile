# Python + real Apache Arrow tooling for the aq demo.
# Scripts are mounted from demo/py at run time, so editing them needs no rebuild.
# polars[rtcompat] runs on CPUs without AVX2 (common in VMs); it is a little slower.
FROM python:3.12-slim
RUN pip install --no-cache-dir pyarrow==26.0.1 "polars[rtcompat]==2.2.0" numpy==2.5.5
ENV HOME=/tmp PYTHONUNBUFFERED=1
WORKDIR /data
