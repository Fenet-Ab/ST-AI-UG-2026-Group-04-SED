# AI Feynman 2.0 (https://github.com/SJ001/AI-Feynman) compiles Fortran code
# through numpy.distutils, which newer Python versions no longer have.
FROM python:3.7-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential gfortran git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "setuptools<60" wheel "numpy==1.19.5" "matplotlib==3.5.3" \
    "seaborn==0.12.2" "scikit-learn==1.0.2" "sortedcontainers==2.4.0" "sympy==1.7.1" \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch==1.9.1+cpu" "torchvision==0.10.1+cpu" --extra-index-url https://pypi.org/simple
RUN git init -q /opt/aif && cd /opt/aif \
    && git remote add origin https://github.com/SJ001/AI-Feynman.git \
    && git fetch -q --depth 1 origin a05bc4a5be23d6eb3e1d0b2f7eb1ab5b78a920ad \
    && git checkout -q FETCH_HEAD \
    && pip install --no-cache-dir --no-deps --no-build-isolation .
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY search.py /opt/search.py
WORKDIR /tmp
CMD ["python", "/opt/search.py"]
