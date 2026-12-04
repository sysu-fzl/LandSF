MODULE MOD_Socket
    USE, INTRINSIC :: iso_c_binding
    IMPLICIT NONE

    integer, parameter :: AF_INET = 2, SOCK_STREAM = 1
    integer, parameter :: INADDR_ANY = 0

    ! 共用地址结构体（服务器/客户端都用，避免重复定义）
    type, bind(C) :: sockaddr_in
        integer(c_short) :: sin_family = AF_INET
        integer(c_short) :: sin_port
        integer(c_int) :: sin_addr
        character(c_char) :: sin_zero(8) = c_null_char
    end type

    ! Socket file descriptors (accessible via USE MOD_Socket)
    integer(c_int), public :: server_sock_fd = -1
    integer(c_int), public :: client_sock_fd = -1

    INTERFACE

        FUNCTION c_socket(d, t, p) bind(C, name='socket')
            import :: c_int
            integer(c_int), value :: d,t,p
            integer(c_int) :: c_socket
        END FUNCTION

        FUNCTION c_bind(s, a, al) bind(C, name='bind')
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: s
            type(c_ptr), value :: a
            integer(c_size_t), value :: al
            integer(c_int) :: c_bind
        END FUNCTION

        FUNCTION c_listen(s, b) bind(C, name='listen')
            import :: c_int
            integer(c_int), value :: s,b
            integer(c_int) :: c_listen
        END FUNCTION

        FUNCTION c_accept(s, a, al) bind(C, name='accept')
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: s
            type(c_ptr), value :: a
            integer(c_size_t), intent(out) :: al
            integer(c_int) :: c_accept
        END FUNCTION

        FUNCTION c_connect(s, a, al) bind(C, name='connect')
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: s
            type(c_ptr), value :: a
            integer(c_size_t), value :: al
            integer(c_int) :: c_connect
        END FUNCTION

        FUNCTION c_recv(s, b, l, f) bind(C, name='recv')
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: s,f
            type(c_ptr), value :: b
            integer(c_size_t), value :: l
            integer(c_int) :: c_recv
        END FUNCTION

        FUNCTION c_send(s, b, l, f) bind(C, name='send')
            import :: c_int, c_ptr, c_size_t
            integer(c_int), value :: s,f
            type(c_ptr), value :: b
            integer(c_size_t), value :: l
            integer(c_int) :: c_send
        END FUNCTION

        FUNCTION c_close(s) bind(C, name='close')
            import :: c_int
            integer(c_int), value :: s
            integer(c_int) :: c_close
        END FUNCTION

        FUNCTION c_htons(p) bind(C, name='htons')
            import :: c_short
            integer(c_short), value :: p
            integer(c_short) :: c_htons
        END FUNCTION

        FUNCTION c_htonl(i) bind(C, name='htonl')
            import :: c_int
            integer(c_int), value :: i
            integer(c_int) :: c_htonl
        END FUNCTION

    END INTERFACE

    INTERFACE recv_array
        MODULE procedure recv_array_real8_1d
        MODULE procedure recv_array_real8_2d
        MODULE procedure recv_array_real8_3d
    END INTERFACE recv_array

    INTERFACE send_array
        MODULE procedure send_array_real8_1d
        MODULE procedure send_array_real8_2d
        MODULE procedure send_array_real8_3d
    END INTERFACE send_array

CONTAINS

    FUNCTION ip_str_to_int(ip_str) RESULT(ip_int)

        character(len=*), intent(in) :: ip_str
        integer :: ip_int, a,b,c,d, pos1,pos2,pos3

        pos1 = index(ip_str, '.')
        pos2 = index(ip_str(pos1+1:), '.') + pos1
        pos3 = index(ip_str(pos2+1:), '.') + pos2

        read(ip_str(1:pos1-1), *) a
        read(ip_str(pos1+1:pos2-1), *) b
        read(ip_str(pos2+1:pos3-1), *) c
        read(ip_str(pos3+1:), *) d

        ip_int = ishft(a,24)+ishft(b,16)+ishft(c,8)+d

    END FUNCTION ip_str_to_int

    SUBROUTINE send_bytes(sock_fd, cp, nbytes, ret)

        ! Send exactly nbytes via blocking socket
        integer(c_int), intent(in) :: sock_fd
        type(c_ptr), value :: cp
        integer(c_size_t) :: nbytes
        integer(c_int), intent(out) :: ret

        ret = c_send(sock_fd, cp, nbytes, 0_c_int)

    END SUBROUTINE send_bytes

    SUBROUTINE recv_bytes(sock_fd, cp, nbytes, ret)

        ! Receive exactly nbytes, looping until all bytes are received
        integer(c_int), intent(in) :: sock_fd
        type(c_ptr), value :: cp
        integer(c_size_t), intent(in) :: nbytes
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: received, remain
        integer(c_int) :: n
        character(kind=c_char, len=1), pointer :: buf(:)

        ! Map raw memory as character array for indexed access
        call c_f_pointer(cp, buf, [int(nbytes, kind=4)])

        received = 0
        remain = nbytes
        do while (received < nbytes)
            n = c_recv(sock_fd, c_loc(buf(received + 1)), int(remain, c_size_t), 0_c_int)
            if (n <= 0) then
                ret = -1
                return
            end if
            received = received + n
            remain = remain - n
        end do
        ret = 0

    END SUBROUTINE recv_bytes

    SUBROUTINE send_bool(sock_fd, val, ret)

        integer(c_int), intent(in) :: sock_fd
        logical, intent(in) :: val
        integer(c_int), intent(out) :: ret
        character(kind=c_char, len=1), target :: buf
        buf = char(merge(1, 0, val), c_char)
        ret = c_send(sock_fd, c_loc(buf), 1_c_size_t, 0_c_int)

    END SUBROUTINE send_bool

    SUBROUTINE recv_bool(sock_fd, val, ret)

        integer(c_int), intent(in) :: sock_fd
        logical, intent(out) :: val
        integer(c_int), intent(out) :: ret
        character(kind=c_char, len=1), target :: buf
        ret = c_recv(sock_fd, c_loc(buf), 1_c_size_t, 0_c_int)
        val = (iachar(buf) == 1)

    END SUBROUTINE recv_bool

    SUBROUTINE send_int(sock_fd, val, ret)

        integer(c_int), intent(in) :: sock_fd
        integer, intent(in) :: val
        integer(c_int), intent(out) :: ret
        integer(c_int), target :: val_c
        val_c = int(val, c_int)
        ret = c_send(sock_fd, c_loc(val_c), 4_c_size_t, 0_c_int)

    END SUBROUTINE send_int

    SUBROUTINE recv_int(sock_fd, val, ret)

        integer(c_int), intent(in) :: sock_fd
        integer, intent(out) :: val
        integer(c_int), intent(out) :: ret
        integer(c_int), target :: val_c
        ret = c_recv(sock_fd, c_loc(val_c), 4_c_size_t, 0_c_int)
        val = int(val_c, kind=4)

    END SUBROUTINE recv_int

    SUBROUTINE recv_array_real8_1d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(out) :: arr(:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call recv_bytes(sock_fd, c_loc(arr), num_bytes, ret)

    END SUBROUTINE recv_array_real8_1d

    SUBROUTINE recv_array_real8_2d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(out) :: arr(:,:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call recv_bytes(sock_fd, c_loc(arr(1,1)), num_bytes, ret)

    END SUBROUTINE recv_array_real8_2d

    SUBROUTINE recv_array_real8_3d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(out) :: arr(:,:,:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call recv_bytes(sock_fd, c_loc(arr(1,1,1)), num_bytes, ret)

    END SUBROUTINE recv_array_real8_3d

    SUBROUTINE recv_array_real8_4d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(out) :: arr(:,:,:,:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call recv_bytes(sock_fd, c_loc(arr), num_bytes, ret)

    END SUBROUTINE recv_array_real8_4d

    SUBROUTINE send_array_real8_1d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(in) :: arr(:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call send_bytes(sock_fd, c_loc(arr), num_bytes, ret)

    END SUBROUTINE send_array_real8_1d

    SUBROUTINE send_array_real8_2d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(in) :: arr(:,:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call send_bytes(sock_fd, c_loc(arr), num_bytes, ret)

    END SUBROUTINE send_array_real8_2d

    SUBROUTINE send_array_real8_3d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(in) :: arr(:,:,:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call send_bytes(sock_fd, c_loc(arr), num_bytes, ret)

    END SUBROUTINE send_array_real8_3d

    SUBROUTINE send_array_real8_4d(sock_fd, arr, ret)

        USE MOD_Precision
        integer(c_int), intent(in) :: sock_fd
        real(r8), target, intent(in) :: arr(:,:,:,:)
        integer(c_int), intent(out) :: ret

        integer(c_size_t) :: num_bytes

        num_bytes = int(size(arr), c_size_t) * 8_c_size_t
        call send_bytes(sock_fd, c_loc(arr), num_bytes, ret)

    END SUBROUTINE send_array_real8_4d

    SUBROUTINE init_socket_server(port, addr_str, ret)

        ! Initialize socket server with full IP resolution and error handling
        ! Input:
        !   port - port number to bind to
        !   addr_str - IP address string to bind (e.g., "0.0.0.0" for any)
        ! Output:
        !   ret - return code (0 = success, negative = error)
        ! Module variables set: server_sock_fd, client_sock_fd

        integer(c_int), intent(in) :: port
        character(len=*), intent(in) :: addr_str
        integer(c_int), intent(out) :: ret

        integer(c_int) :: sock_fd, sock_ret, ip_addr
        type(sockaddr_in), target :: server_addr
        type(sockaddr_in), target :: client_addr
        integer(c_size_t) :: addr_len = 16
        character(len=256) :: ip_str, port_str
        integer :: ip1, ip2, ip3, ip4, i, j
        character(len=3) :: tmp

        server_sock_fd = -1
        client_sock_fd = -1

        ! Get master node IP address from environment
        CALL getenv('HOSTNAME', ip_str)
        IF (trim(ip_str) == '') THEN
            CALL getenv('HOST', ip_str)
        ENDIF
        IF (trim(ip_str) /= '') THEN
            print *, '[MOD_Socket] Master hostname: ' // trim(ip_str)
        ENDIF

        ! Get IP address via system command
        CALL execute_command_line('hostname -I 2>/dev/null | tr -d ''\n'' > ./colm_ip.txt')
        OPEN(10, file='./colm_ip.txt', status='old', action='read')
        READ(10, '(A)') ip_str
        CLOSE(10)
        CALL execute_command_line('rm -f ./colm_ip.txt')
        ip_str = trim(ip_str)
        write(port_str, '(I0)') port
        IF (trim(ip_str) /= '') THEN
            print *, '[MOD_Socket] Master IPs: ' // trim(ip_str) // ', Port: ' // trim(port_str)
        ENDIF

        ! Determine IP address to bind
        IF (addr_str /= '0.0.0.0') THEN
            ! convert IP string to integer
            ip_addr = 0
            CALL parse_ip_string(addr_str, ip_addr)
            print *, '[MOD_Socket] Binding to specified address: ' // trim(addr_str)
        ELSE
            ip_addr = INADDR_ANY
        ENDIF

        ! Create socket
        sock_fd = c_socket(AF_INET, SOCK_STREAM, 0)
        IF (sock_fd < 0) THEN
            print *, '[MOD_Socket] Error: Failed to create socket!'
            ret = -1
            RETURN
        ENDIF

        server_addr%sin_family = AF_INET
        server_addr%sin_port   = c_htons(int(port, c_short))
        server_addr%sin_addr   = c_htonl(ip_addr)

        ! Bind socket
        sock_ret = c_bind(sock_fd, c_loc(server_addr), addr_len)
        IF (sock_ret /= 0) THEN
            print *, '[MOD_Socket] Error: Failed to bind socket! Check port and address settings.'
            ret = -2
            RETURN
        ENDIF

        ! Listen for connections
        sock_ret = c_listen(sock_fd, 5)
        IF (sock_ret /= 0) THEN
            print *, '[MOD_Socket] Error: Failed to listen on socket! Check socket settings.'
            ret = -3
            RETURN
        ENDIF

        print *, '[MOD_Socket] Socket initialized successfully, port:', port

        ! Accept client connection
        client_sock_fd = c_accept(sock_fd, c_loc(client_addr), addr_len)
        IF (client_sock_fd < 0) THEN
            print *, '[MOD_Socket] Error: Failed to accept client connection! Check socket settings.'
            ret = -4
            RETURN
        ENDIF

        ! Keep server socket open (will be closed in end_socket_server)
        server_sock_fd = sock_fd
        ret = 0  ! success

    END SUBROUTINE init_socket_server

    SUBROUTINE end_socket_server(ret)

        ! Close both server and client sockets
        ! Output:
        !   ret - return code (0 = success, negative = error)
        ! Uses module variables: server_sock_fd, client_sock_fd

        integer(c_int), intent(out) :: ret

        ret = 0
        IF (client_sock_fd > 0) THEN
            IF (c_close(client_sock_fd) /= 0) ret = -1
            client_sock_fd = -1
        ENDIF
        IF (server_sock_fd > 0) THEN
            IF (c_close(server_sock_fd) /= 0) ret = -1
            server_sock_fd = -1
        ENDIF

    END SUBROUTINE end_socket_server

    SUBROUTINE parse_ip_string(ip_str, ip_addr)
        ! Convert IP string "xxx.xxx.xxx.xxx" to integer
        IMPLICIT NONE
        character(len=*), intent(in) :: ip_str
        integer, intent(out) :: ip_addr

        integer :: i, j, ip1, ip2, ip3, ip4
        character(len=3) :: tmp

        i = 1
        j = index(ip_str, '.') - 1
        IF (j < 0) RETURN
        tmp = ip_str(i:j)
        read(tmp, '(I3)') ip1

        i = j + 2
        j = index(ip_str(i:), '.') + i - 2
        tmp = ip_str(i:j)
        read(tmp, '(I3)') ip2

        i = j + 2
        j = index(ip_str(i:), '.') + i - 2
        tmp = ip_str(i:j)
        read(tmp, '(I3)') ip3

        i = j + 2
        j = len(trim(ip_str))
        tmp = ip_str(i:j)
        read(tmp, '(I3)') ip4

        ip_addr = ip1*256**3 + ip2*256**2 + ip3*256 + ip4
    END SUBROUTINE parse_ip_string

END MODULE MOD_Socket
