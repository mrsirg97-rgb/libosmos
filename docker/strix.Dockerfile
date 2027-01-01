# osmos for Strix Halo and Gorgon Halo (gfx1151), GPU and NPU: docker/compose.yaml runs it
FROM registry.fedoraproject.org/fedora:44 AS xrt
RUN dnf install -y --setopt=install_weak_deps=False boost-devel boost-static boost-filesystem boost-program-options cmake curl \
      elfutils-devel gcc gcc-c++ git glibc-static gnutls-devel gtest-devel hostname json-glib-devel jq libcurl-devel libdrm-devel \
      libffi-devel libstdc++-static libudev-devel libuuid-devel libyaml-devel make ocl-icd-devel opencl-headers openssl-devel \
      pciutils perl pkgconf-pkg-config protobuf-compiler protobuf-devel pybind11-devel python3-devel python3-jinja2 \
      python3-markdown python3-pyyaml rapidjson-devel rpm-build systemd-devel systemtap-sdt-devel unzip which zlib-static && \
    dnf clean all
ARG XDNA_COMMIT=9cb5f442865b8eefd003fa5beee26f99fbc083f3
RUN git clone -q --filter=blob:none https://github.com/amd/xdna-driver /x && cd /x && git checkout -q "$XDNA_COMMIT" && \
    git submodule update -q --init --depth 1 vtd && git submodule update -q --init xrt && \
    git -C xrt submodule update -q --init --recursive --depth 1 && \
    cmake -S /x -B /b -DCMAKE_BUILD_TYPE=Release -DSKIP_KMOD=1 -DBUILD_VXDNA=0 -DCMAKE_INSTALL_PREFIX=/opt/xilinx && \
    make -C /b -j"$(nproc)" && \
    mkdir -p /out/opt/xilinx/xrt/lib64 /out/usr/share/licenses/xrt /include && \
    cp -P /b/xrt/src/runtime_src/core/common/libxrt_coreutil.so* /b/xrt/src/runtime_src/core/pcie/linux/libxrt_core.so* \
      /b/src/shim/libxrt_driver_xdna.so* /out/opt/xilinx/xrt/lib64/ && cp /x/xrt/LICENSE /out/usr/share/licenses/xrt/ && \
    cp -r /x/xrt/src/runtime_src/core/include/xrt /b/xrt/src/gen/xrt /include/ && \
    cd / && rm -rf /b /x

FROM registry.fedoraproject.org/fedora:44 AS build
ARG ROCM_VERSION=10.1
COPY docker/rocm.repo /etc/yum.repos.d/rocm.repo
RUN dnf install -y --setopt=install_weak_deps=False gcc gcc-c++ make libuuid-devel \
      amdrocm-llvm${ROCM_VERSION} amdrocm-runtime-devel${ROCM_VERSION} && \
    dnf clean all
COPY --from=xrt /out/ /
COPY --from=xrt /include/ /usr/local/include/
RUN ln -s /opt/xilinx/xrt/lib64/libxrt_coreutil.so /usr/lib64/ && echo /opt/xilinx/xrt/lib64 > /etc/ld.so.conf.d/xrt.conf && ldconfig
WORKDIR /src
COPY . .
RUN make -j"$(nproc)" serve api NPU=1 ROCM=/opt/rocm/core-${ROCM_VERSION} && \
    mkdir -p /out/opt/osmos/bin /out/opt/osmos/tools /out/opt/osmos/docker && \
    ldd bin/osmos-serve | awk '$3 ~ "^/opt/rocm/" {print $3}' | xargs cp -L --parents -t /out && \
    cp bin/osmos-serve bin/osmos-api /out/opt/osmos/bin/ && \
    cp -r tools/install tools/convert /out/opt/osmos/tools/ && cp docker/start.py /out/opt/osmos/docker/ && \
    cp -r include LICENSE /out/opt/osmos/ && \
    rm -rf build bin lib

FROM registry.fedoraproject.org/fedora-minimal:44
RUN microdnf install -y --setopt=install_weak_deps=0 libstdc++ libatomic libuuid python3 python3-huggingface-hub && microdnf clean all
COPY --from=xrt /out/ /
COPY --from=build /out/ /
RUN echo /opt/xilinx/xrt/lib64 > /etc/ld.so.conf.d/xrt.conf && ldconfig && \
    for f in /opt/osmos/bin/* /opt/xilinx/xrt/lib64/*.so.2; do ! ldd $f | grep 'not found' || exit 1; done && \
    python3 /opt/osmos/tools/install/osmos_install.py --list > /dev/null
ENV XILINX_XRT=/opt/xilinx/xrt OSMOS_MODELS=/models HF_HUB_DISABLE_XET=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python3", "/opt/osmos/docker/start.py"]
