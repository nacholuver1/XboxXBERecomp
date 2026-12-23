#pragma once
// Linux only: Winsock names on POSIX sockets (from falk/crimson-skies-hrr-nx, MIT, sdk/harness/compat/winsock2.h)
#include <windows.h>

#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/ioctl.h>
constexpr long FIONREAD_POSIX = FIONREAD;
#include <sys/socket.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <thread>
typedef int SOCKET; typedef unsigned long u_long;
#define INVALID_SOCKET (-1)
#define MAKEWORD(a, b) ((WORD)(((a) & 0xff) | (((b) & 0xff) << 8)))
struct WSADATA { int x; };
inline int WSAStartup(WORD, WSADATA*) { return 0; }
enum { WSAEWOULDBLOCK = 10035, WSAECONNRESET = 10054, WSAEINVAL = 10022, WSAENOTSOCK = 10038, WSAEAFNOSUPPORT = 10047,
       WSAESOCKTNOSUPPORT = 10044, WSAETIMEDOUT = 10060, WSAHOST_NOT_FOUND = 11001, WSA_IO_PENDING = 997,
       WSA_IO_INCOMPLETE = 996, WSA_OPERATION_ABORTED = 995, WSAEINPROGRESS = 10036, WSAENOTCONN = 10057,
       WSAECONNREFUSED = 10061, WSAEADDRINUSE = 10048, WSAEMSGSIZE = 10040, WSAEINTR = 10004, WSAEBADF = 10009,
       WSAENETUNREACH = 10051, WSAEHOSTUNREACH = 10065, WSAEACCES = 10013, WSAEADDRNOTAVAIL = 10049, WSAEISCONN = 10056,
       WSAECONNABORTED = 10053, WSAENETDOWN = 10050 };
// a Linux errno as the Winsock code the guest expects (it never sees the host's numbers)
inline int ws_errno(int e) {
    switch (e) {
        case 0: return 0;
        case EAGAIN: return WSAEWOULDBLOCK;  // EWOULDBLOCK is the same number
        case EINPROGRESS: return WSAEINPROGRESS;
        case EALREADY: return 10037;  // WSAEALREADY
        case EINTR: return WSAEINTR;
        case ENOTSOCK: return WSAENOTSOCK;
        case EBADF: return WSAEBADF;
        case EFAULT: return 10014;  // WSAEFAULT
        case EACCES: return WSAEACCES;
        case ECONNRESET: return WSAECONNRESET; case ECONNABORTED: return WSAECONNABORTED; case EPIPE: return WSAECONNRESET;
        case ENOTCONN: return WSAENOTCONN; case EISCONN: return WSAEISCONN;
        case ECONNREFUSED: return WSAECONNREFUSED; case ETIMEDOUT: return WSAETIMEDOUT;
        case EADDRINUSE: return WSAEADDRINUSE; case EADDRNOTAVAIL: return WSAEADDRNOTAVAIL;
        case ENETUNREACH: return WSAENETUNREACH; case EHOSTUNREACH: return WSAEHOSTUNREACH; case ENETDOWN: return WSAENETDOWN;
        case ENOBUFS: return 10055;  // WSAENOBUFS
        case EMSGSIZE: return WSAEMSGSIZE;
        case EPROTOTYPE: return 10041;  // WSAEPROTOTYPE
        case ENOPROTOOPT: return 10042;  // WSAENOPROTOOPT
        case EPROTONOSUPPORT: return 10043;  // WSAEPROTONOSUPPORT
        case EAFNOSUPPORT: return WSAEAFNOSUPPORT;
        case EMFILE: return 10024;  // WSAEMFILE
        case EINVAL: return WSAEINVAL;
        default: return WSAEINVAL;
    }
}
inline int WSAGetLastError() {
    // a non-blocking connect reports WSAEWOULDBLOCK in Winsock, and the xnet code waits on that
    if (errno == EINPROGRESS) return WSAEWOULDBLOCK;
    return ws_errno(errno);
}
inline int closesocket(SOCKET s) { return close(s); }
// Winsock's FIONBIO and FIONREAD
#undef FIONBIO
#define FIONBIO long(0x8004667E)
inline int ioctlsocket(SOCKET s, long cmd, u_long* v) {
    if (cmd == 0x4004667F) cmd = FIONREAD_POSIX;
    if (cmd == (long)FIONBIO) { int f = fcntl(s, F_GETFL); return fcntl(s, F_SETFL, *v ? f | O_NONBLOCK : f & ~O_NONBLOCK); }
    int n = 0; int r = ioctl(s, cmd, &n); *v = (u_long)n; return r;
}
inline int WSAIoctl(SOCKET, DWORD, void*, DWORD, void*, DWORD, DWORD*, void*, void*) { return 0; }
struct ws_fd_set { unsigned fd_count; SOCKET fd_array[64]; };
#define fd_set ws_fd_set
#undef FD_ZERO
#undef FD_SET
#undef FD_ISSET
#undef FD_SETSIZE
#define FD_SETSIZE 64
#define FD_ZERO(p) ((p)->fd_count = 0)
#define FD_SET(s, p) ((p)->fd_array[(p)->fd_count++] = (s))
inline bool ws_isset(SOCKET s, const ws_fd_set* p) { for (unsigned i = 0; i < p->fd_count; i++) if (p->fd_array[i] == s) return true; return false; }
#define FD_ISSET(s, p) ws_isset((s), (p))
inline int ws_select(int, ws_fd_set* r, ws_fd_set* w, ws_fd_set* e, timeval* tv) {
    pollfd fds[192]; int n = 0;
    ws_fd_set* sets[3] = {r, w, e}; short ev[3] = {POLLIN, POLLOUT, POLLPRI};
    for (int k = 0; k < 3; k++) if (sets[k]) for (unsigned i = 0; i < sets[k]->fd_count; i++) fds[n++] = {sets[k]->fd_array[i], ev[k], 0};
    int ms = tv ? int(tv->tv_sec * 1000 + tv->tv_usec / 1000) : -1;
    int rc = poll(fds, n, ms);
    if (rc < 0) return rc;
    int total = 0, j = 0;
    for (int k = 0; k < 3; k++) {
        if (!sets[k]) continue;
        ws_fd_set out{}; for (unsigned i = 0; i < sets[k]->fd_count; i++, j++)
            if (fds[j].revents & (ev[k] | POLLERR | POLLHUP)) out.fd_array[out.fd_count++] = fds[j].fd;
        total += out.fd_count; *sets[k] = out;
    }
    return total;
}
#define select ws_select
inline int getsockname(SOCKET s, sockaddr* a, int* l) { socklen_t n = socklen_t(*l); int r = ::getsockname(s, a, &n); *l = int(n); return r; }
inline int getpeername(SOCKET s, sockaddr* a, int* l) { socklen_t n = socklen_t(*l); int r = ::getpeername(s, a, &n); *l = int(n); return r; }
inline ssize_t recvfrom(SOCKET s, char* b, int len, int f, sockaddr* a, int* l) { socklen_t n = socklen_t(*l); ssize_t r = ::recvfrom(s, b, size_t(len), f, a, &n); *l = int(n); return r; }
inline SOCKET accept(SOCKET s, sockaddr* a, int* l) { socklen_t n = l ? socklen_t(*l) : 0; SOCKET r = ::accept(s, a, l ? &n : nullptr); if (l) *l = int(n); return r; }
// Winsock option numbers to POSIX
inline void ws_opt(int& level, int& opt) {
    if (level != 0xFFFF) return;
    level = SOL_SOCKET;
    switch (opt) {
        case 4: opt = SO_REUSEADDR; break; case 0x20: opt = SO_BROADCAST; break; case 0x1001: opt = SO_SNDBUF; break;
        case 0x1002: opt = SO_RCVBUF; break; case 0x1007: opt = SO_ERROR; break; case 0x80: opt = SO_LINGER; break;
        case 8: opt = SO_KEEPALIVE; break; case 0x1008: opt = SO_TYPE; break;
    }
}
inline int setsockopt(SOCKET s, int lv, int o, const char* v, int l) { ws_opt(lv, o); return ::setsockopt(s, lv, o, static_cast<const void*>(v), socklen_t(l)); }
inline int getsockopt(SOCKET s, int lv, int o, char* v, int* l) {
    ws_opt(lv, o);
    socklen_t n = socklen_t(*l);
    int r = ::getsockopt(s, lv, o, v, &n);
    *l = int(n);
    if (r == 0 && lv == SOL_SOCKET && o == SO_ERROR && n >= sizeof(int)) {  // the guest gets Winsock error codes
        int e;
        std::memcpy(&e, v, sizeof(e));
        e = ws_errno(e);
        std::memcpy(v, &e, sizeof(e));
    }
    return r;
}
