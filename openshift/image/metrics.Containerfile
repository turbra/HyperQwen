FROM registry.access.redhat.com/ubi9/nginx-126@sha256:c9d399b0bded6388a54addc7f3f4096f84bfff9f49790393acf23e6f8569db78

COPY --chmod=0444 openshift/image/metrics-proxy.conf /etc/nginx/metrics-proxy.conf
USER 1001
EXPOSE 9090
STOPSIGNAL SIGQUIT
ENTRYPOINT ["/usr/sbin/nginx"]
CMD ["-c", "/etc/nginx/metrics-proxy.conf", "-g", "daemon off;"]
