DIM in_0 AS INTEGER
DIM in_1 AS INTEGER
WHILE TRUE
    '大电机递进运动（上升沿运动，下降沿取消运动）
    IF IN(0)<>in_0 THEN
        in_0=IN(0)
        IF in_0=1 THEN
            IF IDLE THEN REVERSE AXIS(6)
        ELSE
            CANCEL AXIS(6)
        ENDIF
    ENDIF
    IF IN(1)<>in_1 THEN
        in_1=IN(1)
        IF in_1=1 THEN
            IF IDLE THEN FORWARD AXIS(6)
        ELSE
            CANCEL AXIS(6)
        ENDIF
    ENDIF
    IF IN(0)=IN(1) THEN CANCEL(2) AXIS(6)

WEND
