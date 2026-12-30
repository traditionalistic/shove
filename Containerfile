FROM alpine:3.22 AS build
RUN apk add --no-cache cmake g++ make openssl-dev libsodium-dev libbsd-dev python3 mandoc
WORKDIR /src
COPY CMakeLists.txt LICENSE ./
COPY man/ man/
COPY src/ src/
COPY tests/ tests/
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Release -DSHOVE_PASSWORDS=ON \
    && cmake --build /build --parallel 2 \
    && ctest --test-dir /build --no-tests=error --output-on-failure \
    && cmake --install /build --prefix /install --strip

FROM alpine:3.22
RUN apk add --no-cache --upgrade libcrypto3 libstdc++ libsodium libbsd mandoc
COPY --from=build /install/ /usr/local/
WORKDIR /data
ENTRYPOINT ["/usr/local/bin/shove"]
