DIM xy_1 AS FLOAT(2)
DIM xy_2 AS FLOAT(2)
DIM p AS FLOAT(6)
DIM in_8 AS INTEGER
DIM in_9 AS INTEGER
DIM m AS FLOAT(6)
DEFCONST x1_num 10
DEFCONST y1_num 11
DEFCONST x2_num 12
DEFCONST y2_num 13
DEFCONST maxtheta1 200
DEFCONST maxtheta2 200
DEFCONST safeforce -15000
DIM alpha1 AS FLOAT
DIM theta1 AS FLOAT
DIM alpha2 AS FLOAT
DIM theta2 AS FLOAT
DIM i_i_ticks_preval AS INTEGER '计时
DIM i_f_usetime AS FLOAT
DIM lock_flag AS FLOAT
DIM forceflag AS FLOAT(6)
DIM modelflag AS FLOAT
forceflag=0
lock_flag=0
WHILE TRUE
    IF VR(250)=0 THEN
        modelflag = 0
    ELSE
        modelflag = 1
    ENDIF

    'i_i_ticks_preval=TICKS '计时接口
    '读取模拟量接口，坐标归一化处
    IF IN(8)=1 AND in_8=0 THEN
        IF lock_flag=1 THEN
            lock_flag=0
        ELSE
            lock_flag=1
        ENDIF
        in_8=1
    ENDIF
    IF IN(8)=0 AND in_8=1 THEN
        in_8=0
    ENDIF
    IF IN(9)=1 AND in_9=0 THEN
        IF lock_flag=1 THEN
            lock_flag=0
        ELSE
            lock_flag=1
        ENDIF
        in_9=1
    ENDIF
    IF IN(9)=0 AND in_9=1 THEN
        in_9=0
    ENDIF
    IF lock_flag=0 THEN
        get_x_y(AIN0,AIN1,xy_1)
        get_x_y(AIN2,AIN3,xy_2)
    ENDIF
    '将坐标保存，qt读取用于显示
    VR(x1_num)=xy_1(0)/100
    VR(y1_num)=xy_1(1)/100
    VR(x2_num)=xy_2(0)/100
    VR(y2_num)=xy_2(1)/100
    '计算旋转角和弯曲角
    x1= VR(x1_num)
    y1= VR(y1_num)
    x2= VR(x2_num)
    y2= VR(y2_num)
    alpha1 = calc_alpha(xy_1(1),xy_1(0))
    alpha2 = calc_alpha(xy_2(1),xy_2(0))
    'PRINT alpha2
    theta1=SQR(x1*x1+y1*y1) * maxtheta1 / 180 * PI
    theta2=SQR(x2*x2+y2*y2) * maxtheta2 / 180 * PI
    'PRINT theta2;
    '根据旋转角和弯曲角计算电机移动量
    'alpha1=alpha1+4.4
    calc_motorpos(alpha1,alpha2,theta1,theta2,m)
    m=m*9.2 '减速比18.4，一圈丝杠移动2mm
    m=m*1.5
'    PRINT theta2
    '当电机缓存区为空，读取下一条命令
    BASE(0,1,2,3,4,5)
    IF IDLE THEN
        '控制六个电机进行插补运动（同时运动结束）
        IF modelflag=0 THEN
        IF forceflag(0)=0 AND VR(451)<=safeforce THEN
            p(0)=ENDMOVE AXIS(0)
            forceflag(0)=1
        ENDIF
        IF forceflag(1)=0 AND VR(459)<=safeforce THEN
            p(1)=ENDMOVE AXIS(1)
            forceflag(1)=1
        ENDIF
        IF forceflag(2)=0 AND VR(461)<=safeforce THEN
            p(2)=ENDMOVE AXIS(2)
            forceflag(2)=1
        ENDIF
        IF forceflag(3)=0 AND VR(455)<=safeforce THEN
            p(3)=ENDMOVE AXIS(3)
            forceflag(3)=1
        ENDIF
        IF forceflag(4)=0 AND VR(457)<=safeforce THEN
            p(4)=ENDMOVE AXIS(4)
            forceflag(4)=1
        ENDIF
        IF forceflag(5)=0 AND VR(453)<=safeforce THEN
            p(5)=ENDMOVE AXIS(5)
            forceflag(5)=1
        ENDIF
        '以上为寻找力标记点
        IF VR(451)<=safeforce AND m(1)<p(0) THEN
            MOVEABS(m(1)) AXIS(0)
        ELSEIF VR(451)>safeforce THEN
            IF forceflag(0)=0 THEN
                MOVEABS(m(1)) AXIS(0)
            ELSE
                MOVEABS(min(m(1),p(0))) AXIS(0)
            ENDIF
        ELSE
            MOVEABS(p(0)) AXIS(0)
        ENDIF

        IF VR(459)<=safeforce AND m(2)<p(1) THEN
            MOVEABS(m(2)) AXIS(1)
        ELSEIF VR(459) > safeforce THEN
            IF forceflag(1)=0 THEN
                MOVEABS(m(2)) AXIS(1)
            ELSE
                MOVEABS(min(m(2),p(1))) AXIS(1)
            ENDIF
        ELSE
            MOVEABS(p(1)) AXIS(1)
        ENDIF
'
        IF VR(461)<=safeforce AND m(0)<p(2) THEN
            MOVEABS(m(0)) AXIS(2)
        ELSEIF VR(461)>safeforce THEN
            IF forceflag(2)=0 THEN
                MOVEABS(m(0)) AXIS(2)
            ELSE
                MOVEABS(min(m(0),p(2))) AXIS(2)
            ENDIF
        ELSE
            MOVEABS(p(2)) AXIS(2)
        ENDIF

        IF VR(455)<=safeforce AND m(4)<p(3)THEN
            MOVEABS(m(4)) AXIS(3)
        ELSEIF VR(455)>safeforce THEN
            IF forceflag(3)=0 THEN
                MOVEABS(m(4)) AXIS(3)
            ELSE
                MOVEABS(min(m(4),p(3))) AXIS(3)
            ENDIF
        ELSE
            MOVEABS(p(3)) AXIS(3)
        ENDIF


        IF VR(457)<=safeforce AND m(5)<p(4)THEN
            MOVEABS(m(5)) AXIS(4)
        ELSEIF VR(457)>safeforce THEN
            IF forceflag(4)=0 THEN
                MOVEABS(m(5)) AXIS(4)
        ELSE
            MOVEABS(min(m(5),p(4))) AXIS(4)
        ENDIF
        ELSE
            MOVEABS(p(4)) AXIS(4)
        ENDIF

        IF VR(453)<=safeforce AND m(3)<p(5)THEN
            MOVEABS(m(3)) AXIS(5)
        ELSEIF VR(453)>safeforce THEN
            IF forceflag(5)=0 THEN
                MOVEABS(m(3)) AXIS(5)
            ELSE
                MOVEABS(min(m(3),p(5))) AXIS(5)
            ENDIF
        ELSE
            MOVEABS(p(5)) AXIS(5)
        ENDIF
        '当力小于阈值，为标定时正常运动，标定后取小的。大于阈值后，
'只能执行比标记点小的运
    ELSE
'        MOVEABS(m(0)*1.25) AXIS(2)
'        MOVEABS(m(1)*1.25) AXIS(0)
'        MOVEABS(m(2)) AXIS(1)
'        MOVEABS(m(3)*1.3) AXIS(5)
'        MOVEABS(m(4)*1.1) AXIS(3)
'        MOVEABS(m(5)) AXIS(4)

        MOVEABS(m(0)*1.1) AXIS(2)
        MOVEABS(m(1)*1.1) AXIS(0)
        MOVEABS(m(2)*1.1) AXIS(1)
        MOVEABS(m(3)*1.1) AXIS(5)
        MOVEABS(m(4)*1.1) AXIS(3)
        MOVEABS(m(5)*1.1) AXIS(4)
    ENDIF

'        MOVEABS(m(0)) AXIS(1)
'        MOVEABS(m(1)) AXIS(2)
'        MOVEABS(m(2)) AXIS(0)
'        MOVEABS(m(3)) AXIS(4)
'        MOVEABS(m(4)) AXIS(5)
'        MOVEABS(m(5)) AXIS(3)

    ENDIF
    'i_f_usetime=ABS(i_i_ticks_preval-TICKS)*500/1000 计时，单位ms
    'PRINT i_f_usetim
WEND
