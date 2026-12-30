# python 3
FROM ghcr.io/e-mission/e-mission-server:v5.0.1
LABEL org.opencontainers.image.source=https://github.com/e-mission/em-public-dashboard

VOLUME /plots

ADD environment.yml /

WORKDIR /usr/src/app

RUN /bin/bash -c "source setup/activate.sh && conda env update --name emission --file /environment.yml"

RUN mkdir -p /usr/src/app/saved-notebooks
WORKDIR /usr/src/app/saved-notebooks

COPY bin ./bin
COPY *.ipynb .
COPY *.py .

# Clean up the conda cache and remove test directories, the same way as the
# server's setup_config.sh. Test directories generate false positives in the
# vulnerability scan. Only top-level site-packages/tests is removed, since
# removing package-internal tests/ directories breaks conda's package manifests.
WORKDIR /usr/src/app
RUN /bin/bash -c "source setup/activate.sh && conda clean -t -p -y"
RUN /bin/bash -c "find /root/miniforge-*/pkgs -wholename \*info/test\* -type d | xargs rm -rf"
RUN /bin/bash -c "find /root/miniforge-* -path '*/site-packages/tests' -type d | xargs rm -rf"

# Previous, broader cleanup (removed because it deletes package-internal tests/
# directories, which breaks conda's package manifests when packages are relinked)
# Delete all test packages since they generate false positives in the vulnerability scan
# e.g.
# root/miniconda-4.12.0/pkgs/conda-4.12.0-py38h06a4308_0/info/test/tests/data/env_metadata/py27-osx-no-binary/lib/python2.7/site-packages/requests-2.19.1-py2.7.egg-info/PKG-INFO
# RUN rm -rf /root/miniconda-26.1.1/pkgs/jupyterlab-4.4.6-pyhd8ed1ab_0/site-packages/jupyterlab/staging
# RUN rm -rf /root/miniconda-26.1.1/pkgs/jupyterlab-4.4.6-pyhd8ed1ab_0/site-packages/jupyterlab/tests
# RUN rm -rf /root/miniconda-26.1.1/envs/emission/lib/python3.11/site-packages/jupyterlab/tests
# RUN rm -rf /root/miniconda-26.1.1/lib/python3.12/site-packages/jupyterlab/tests
# RUN /bin/bash -c "find /root/miniforge-*/pkgs -wholename \*staging\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/pkgs -wholename \*tests\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/lib/python*/site-packages -wholename \*info/test\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/lib/python*/site-packages -wholename \*staging\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/lib/python*/site-packages -wholename \*tests\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/envs/emission -wholename \*info/test\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/envs/emission -wholename \*staging\* -type d | xargs rm -rf"
# RUN /bin/bash -c "find /root/miniforge-*/envs/emission -wholename \*tests\* -type d | xargs rm -rf"

WORKDIR /usr/src/app

ADD docker/start_notebook.sh /usr/src/app/.docker/start_notebook.sh
RUN chmod u+x /usr/src/app/.docker/start_notebook.sh

ADD docker/crontab /usr/src/app/crontab

EXPOSE 8888

CMD ["/bin/bash", "/usr/src/app/.docker/start_notebook.sh"]
