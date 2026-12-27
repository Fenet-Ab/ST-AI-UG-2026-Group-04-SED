# uDSR (https://github.com/dso-org/deep-symbolic-optimization) needs
# TensorFlow 1.14, which exists only for Python 3.7 and older.
FROM python:3.7-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "setuptools<60" wheel "cython<3" "numpy==1.19.0" \
    "tensorflow==1.14" "protobuf==3.20.3" "numba==0.53.1" "sympy==1.10.1" \
    "pandas==1.3.5" "scikit-learn==1.0.2" "deap==1.3.3" click pathos seaborn \
    progress tqdm commentjson PyYAML prettytable pytest
RUN git init -q /opt/udsr && cd /opt/udsr \
    && git remote add origin https://github.com/dso-org/deep-symbolic-optimization.git \
    && git fetch -q --depth 1 origin 8348d5b08d1eef6170fdbfd222a492ded990ea12 \
    && git checkout -q FETCH_HEAD \
    && pip install --no-cache-dir --no-deps --no-build-isolation -e ./dso
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=3
COPY search.py /opt/search.py
WORKDIR /tmp
CMD ["python", "/opt/search.py"]
