//@version=6
strategy("Destiny Pro — 4H/1H/15M/5M Cascade", overlay=true,
     initial_capital=10000,
     default_qty_type=strategy.percent_of_equity,
     default_qty_value=2,
     commission_type=strategy.commission.percent,
     commission_value=0.05,
     slippage=2,
     max_boxes_count=500,
     max_lines_count=500,
     max_labels_count=500,
     calc_on_every_tick=false,
     process_orders_on_close=true)

//=====================================================================
// INPUTS
//=====================================================================

grp4H = "01. 4H Major Area"
grp1H = "02. 1H Swing & Premium/Discount"
grp15M = "03. 15M Valid Liquidity Sweep"
grp5M = "04. 5M BOS + OB + FVG"
grpRisk = "05. Risk"
grpSession = "06. Session"
grpVisual = "07. Visuals"

pivot4hLength = input.int(5, "4H pivot strength", minval=2, maxval=30, group=grp4H)
show4HArea = input.bool(true, "Show 4H major area of interest", group=grp4H)

pivot1hLength = input.int(5, "1H pivot strength", minval=2, maxval=30, group=grp1H)
usePremiumDiscount = input.bool(true, "Only trade in premium/discount", group=grp1H)
show1HSwing = input.bool(true, "Show 1H swing HH/LL", group=grp1H)
showPDBoxes = input.bool(true, "Show premium/discount boxes", group=grp1H)

sweepPivotStrength = input.int(8, "15M sweep pivot strength", minval=3, maxval=20, group=grp15M)
minSweepPenetration = input.float(0.15, "Minimum sweep penetration / ATR", minval=0.0, step=0.05, group=grp15M)
sweepLookback = input.int(12, "Sweep recency (1H bars)", minval=3, maxval=50, group=grp15M)
sweepZoneAtrBuffer = input.float(0.5, "Sweep within this x ATR of zone", minval=0.1, step=0.1, group=grp15M)
showSweepLabels = input.bool(true, "Show 15M valid sweep markers", group=grp15M)

displacementAtrMult = input.float(0.80, "5M displacement body / ATR", minval=0.2, step=0.1, group=grp5M)
obAtrMult = input.float(0.35, "5M OB range / ATR", minval=0.1, step=0.05, group=grp5M)
fvgAtrMult = input.float(0.20, "5M FVG size / ATR", minval=0.05, step=0.05, group=grp5M)
show5MSetup = input.bool(true, "Show 5M BOS/OB/FVG (only when all agree)", group=grp5M)

rrTarget = input.float(3.0, "RR target", minval=1.0, step=0.5, group=grpRisk)
slAtrBuffer = input.float(0.15, "SL ATR buffer", minval=0.0, step=0.05, group=grpRisk)
maxTradesDay = input.int(3, "Max trades/day", minval=1, maxval=10, group=grpRisk)
useRetest = input.bool(true, "Retest entry at OB 50%", group=grpRisk)

useSession = input.bool(true, "Only London + NY (07-16 UTC)", group=grpSession)
showBias = input.bool(true, "Show bias background", group=grpVisual)

//=====================================================================
// 4H MAJOR AREA
//=====================================================================

htf4hHigh = request.security(syminfo.tickerid, "240", ta.pivothigh(high, pivot4hLength, pivot4hLength), lookahead=barmerge.lookahead_off)
htf4hLow = request.security(syminfo.tickerid, "240", ta.pivotlow(low, pivot4hLength, pivot4hLength), lookahead=barmerge.lookahead_off)

var float last4hHigh = na
var float last4hLow = na

if not na(htf4hHigh)
    last4hHigh := htf4hHigh
if not na(htf4hLow)
    last4hLow := htf4hLow

var box box4hHigh = na
var box box4hLow = na

if show4HArea and not na(last4hHigh)
    if not na(box4hHigh)
        box.delete(box4hHigh)
    box4hHigh := box.new(bar_index - 10, last4hHigh + 0.3 * ta.atr(14), bar_index + 50, last4hHigh - 0.3 * ta.atr(14), bgcolor=color.new(#9C27B0, 90), border_color=color.new(#9C27B0, 60), border_width=2, text="4H Major High", text_color=color.new(#9C27B0, 30), text_size=size.small, extend=extend.right)

if show4HArea and not na(last4hLow)
    if not na(box4hLow)
        box.delete(box4hLow)
    box4hLow := box.new(bar_index - 10, last4hLow + 0.3 * ta.atr(14), bar_index + 50, last4hLow - 0.3 * ta.atr(14), bgcolor=color.new(#9C27B0, 90), border_color=color.new(#9C27B0, 60), border_width=2, text="4H Major Low", text_color=color.new(#9C27B0, 30), text_size=size.small, extend=extend.right)

//=====================================================================
// 1H SWING & PREMIUM/DISCOUNT
//=====================================================================

pivot1hHigh = ta.pivothigh(high, pivot1hLength, pivot1hLength)
pivot1hLow = ta.pivotlow(low, pivot1hLength, pivot1hLength)

var float last1hHigh = na
var float prev1hHigh = na
var float last1hLow = na
var float prev1hLow = na

if not na(pivot1hHigh)
    prev1hHigh := last1hHigh
    last1hHigh := pivot1hHigh

if not na(pivot1hLow)
    prev1hLow := last1hLow
    last1hLow := pivot1hLow

bool bias1hBull = not na(last1hHigh) and not na(prev1hHigh) and not na(last1hLow) and not na(prev1hLow) and last1hHigh > prev1hHigh and last1hLow > prev1hLow
bool bias1hBear = not na(last1hHigh) and not na(prev1hHigh) and not na(last1hLow) and not na(prev1hLow) and last1hHigh < prev1hHigh and last1hLow < prev1hLow

float pdHigh = na
float pdLow = na
float pdMid = na

if not na(last1hHigh) and not na(last1hLow)
    pdHigh := last1hHigh
    pdLow := last1hLow
    pdMid := (pdHigh + pdLow) / 2.0

bool inDiscount = close < pdMid
bool inPremium = close > pdMid

if show1HSwing and not na(pivot1hHigh)
    label.new(bar_index - pivot1hLength, pivot1hHigh, "1H HH", style=label.style_label_down, color=color.new(#FF9800, 70), textcolor=#FF9800, size=size.small)

if show1HSwing and not na(pivot1hLow)
    label.new(bar_index - pivot1hLength, pivot1hLow, "1H LL", style=label.style_label_up, color=color.new(#FF9800, 70), textcolor=#FF9800, size=size.small)

var box premiumBox = na
var box discountBox = na

if showPDBoxes and not na(pdHigh) and not na(pdLow)
    if not na(premiumBox)
        box.delete(premiumBox)
    if not na(discountBox)
        box.delete(discountBox)
    
    premiumBox := box.new(bar_index - 20, pdHigh, bar_index + 30, pdMid, bgcolor=color.new(#F23645, 93), border_color=color.new(#F23645, 70), border_width=1, text="PREMIUM", text_color=color.new(#F23645, 30), text_size=size.tiny, extend=extend.right)
    discountBox := box.new(bar_index - 20, pdMid, bar_index + 30, pdLow, bgcolor=color.new(#089981, 93), border_color=color.new(#089981, 70), border_width=1, text="DISCOUNT", text_color=color.new(#089981, 30), text_size=size.tiny, extend=extend.right)

//=====================================================================
// 15M VALID LIQUIDITY SWEEP
//=====================================================================

htf15High = request.security(syminfo.tickerid, "15", ta.pivothigh(high, sweepPivotStrength, sweepPivotStrength), lookahead=barmerge.lookahead_off)
htf15Low = request.security(syminfo.tickerid, "15", ta.pivotlow(low, sweepPivotStrength, sweepPivotStrength), lookahead=barmerge.lookahead_off)
htf15Close = request.security(syminfo.tickerid, "15", close, lookahead=barmerge.lookahead_off)
htf15HighSeries = request.security(syminfo.tickerid, "15", high, lookahead=barmerge.lookahead_off)
htf15LowSeries = request.security(syminfo.tickerid, "15", low, lookahead=barmerge.lookahead_off)
htf15Atr = request.security(syminfo.tickerid, "15", ta.atr(14), lookahead=barmerge.lookahead_off)

var float last15High = na
var float last15Low = na

if not na(htf15High)
    last15High := htf15High
if not na(htf15Low)
    last15Low := htf15Low

var float sweptHighLevel = na
var int sweptHighBar = na
var float sweptLowLevel = na
var int sweptLowBar = na

bool sweep15High = not na(last15High) and htf15HighSeries > last15High + htf15Atr * minSweepPenetration and htf15Close < last15High
bool sweep15Low = not na(last15Low) and htf15LowSeries < last15Low - htf15Atr * minSweepPenetration and htf15Close > last15Low

bool near1hHigh = not na(last1hHigh) and math.abs(last15High - last1hHigh) <= htf15Atr * sweepZoneAtrBuffer
bool near1hLow = not na(last1hLow) and math.abs(last15Low - last1hLow) <= htf15Atr * sweepZoneAtrBuffer
bool near4hHigh = not na(last4hHigh) and math.abs(last15High - last4hHigh) <= htf15Atr * sweepZoneAtrBuffer
bool near4hLow = not na(last4hLow) and math.abs(last15Low - last4hLow) <= htf15Atr * sweepZoneAtrBuffer

bool validSweepHigh = sweep15High and (near1hHigh or near4hHigh)
bool validSweepLow = sweep15Low and (near1hLow or near4hLow)

if validSweepHigh
    sweptHighLevel := last15High
    sweptHighBar := bar_index

if validSweepLow
    sweptLowLevel := last15Low
    sweptLowBar := bar_index

bool recentHighSweep = not na(sweptHighBar) and (bar_index - sweptHighBar) <= sweepLookback
bool recentLowSweep = not na(sweptLowBar) and (bar_index - sweptLowBar) <= sweepLookback

if showSweepLabels and validSweepHigh
    line.new(bar_index - 2, sweptHighLevel, bar_index + 5, sweptHighLevel, color=color.new(#F23645, 30), width=1)
    label.new(bar_index + 5, sweptHighLevel, "15M SSL Swept", style=label.style_label_left, color=color.new(#F23645, 80), textcolor=#F23645, size=size.small)

if showSweepLabels and validSweepLow
    line.new(bar_index - 2, sweptLowLevel, bar_index + 5, sweptLowLevel, color=color.new(#089981, 30), width=1)
    label.new(bar_index + 5, sweptLowLevel, "15M BSL Swept", style=label.style_label_left, color=color.new(#089981, 80), textcolor=#089981, size=size.small)

//=====================================================================
// 5M SETUP
//=====================================================================

htf5Close = request.security(syminfo.tickerid, "5", close, lookahead=barmerge.lookahead_off)
htf5High = request.security(syminfo.tickerid, "5", high, lookahead=barmerge.lookahead_off)
htf5Low = request.security(syminfo.tickerid, "5", low, lookahead=barmerge.lookahead_off)
htf5Open = request.security(syminfo.tickerid, "5", open, lookahead=barmerge.lookahead_off)
htf5Atr = request.security(syminfo.tickerid, "5", ta.atr(14), lookahead=barmerge.lookahead_off)

htf5PivotHigh = request.security(syminfo.tickerid, "5", ta.pivothigh(high, 3, 3), lookahead=barmerge.lookahead_off)
htf5PivotLow = request.security(syminfo.tickerid, "5", ta.pivotlow(low, 3, 3), lookahead=barmerge.lookahead_off)

var float last5High = na
var float last5Low = na

if not na(htf5PivotHigh)
    last5High := htf5PivotHigh
if not na(htf5PivotLow)
    last5Low := htf5PivotLow

bool bull5BOS = not na(last5High) and htf5Close > last5High and htf5Close[1] <= last5High
bool bear5BOS = not na(last5Low) and htf5Close < last5Low and htf5Close[1] >= last5Low

bool bull5Displace = bull5BOS and (htf5Close - htf5Open) >= htf5Atr * displacementAtrMult
bool bear5Displace = bear5BOS and (htf5Open - htf5Close) >= htf5Atr * displacementAtrMult

bool bull5FVG = bull5Displace and htf5Low > htf5High[2] and (htf5Low - htf5High[2]) >= htf5Atr * fvgAtrMult
bool bear5FVG = bear5Displace and htf5High < htf5Low[2] and (htf5Low[2] - htf5High) >= htf5Atr * fvgAtrMult

var float ob5High = na
var float ob5Low = na

if bull5Displace
    for i = 1 to 5
        float h = request.security(syminfo.tickerid, "5", high[i], lookahead=barmerge.lookahead_off)
        float l = request.security(syminfo.tickerid, "5", low[i], lookahead=barmerge.lookahead_off)
        float o = request.security(syminfo.tickerid, "5", open[i], lookahead=barmerge.lookahead_off)
        float c = request.security(syminfo.tickerid, "5", close[i], lookahead=barmerge.lookahead_off)
        if c < o
            ob5High := h
            ob5Low := l
            break

if bear5Displace
    for i = 1 to 5
        float h = request.security(syminfo.tickerid, "5", high[i], lookahead=barmerge.lookahead_off)
        float l = request.security(syminfo.tickerid, "5", low[i], lookahead=barmerge.lookahead_off)
        float o = request.security(syminfo.tickerid, "5", open[i], lookahead=barmerge.lookahead_off)
        float c = request.security(syminfo.tickerid, "5", close[i], lookahead=barmerge.lookahead_off)
        if c > o
            ob5High := h
            ob5Low := l
            break

//=====================================================================
// MASTER VALIDITY
//=====================================================================

bool validLongSetup = bias1hBull and recentLowSweep and bull5Displace and bull5FVG and inDiscount and not na(ob5High) and not na(ob5Low)
bool validShortSetup = bias1hBear and recentHighSweep and bear5Displace and bear5FVG and inPremium and not na(ob5High) and not na(ob5Low)

//=====================================================================
// SESSION & EXECUTION
//=====================================================================

bool inSession = not useSession or (hour(time, "UTC") >= 7 and hour(time, "UTC") < 16)

var int tradesToday = 0
var int lastTradeDay = na
int today = dayofmonth(time, "UTC")
if na(lastTradeDay) or today != lastTradeDay
    tradesToday := 0
    lastTradeDay := today

bool canTrade = inSession and tradesToday < maxTradesDay and strategy.position_size == 0
bool finalLong = canTrade and validLongSetup
bool finalShort = canTrade and validShortSetup

if finalLong
    float entry = close
    float sl = ob5Low - htf5Atr * slAtrBuffer
    float risk = entry - sl
    float tp = entry + risk * rrTarget
    if risk > 0
        if useRetest
            float retest = ob5Low + (ob5High - ob5Low) * 0.5
            strategy.entry("Long", strategy.long, limit=retest)
            strategy.exit("Long TP/SL", "Long", stop=sl, limit=tp)
        else
            strategy.entry("Long", strategy.long)
            strategy.exit("Long TP/SL", "Long", stop=sl, limit=tp)
        tradesToday += 1

if finalShort
    float entry = close
    float sl = ob5High + htf5Atr * slAtrBuffer
    float risk = sl - entry
    float tp = entry - risk * rrTarget
    if risk > 0
        if useRetest
            float retest = ob5High - (ob5High - ob5Low) * 0.5
            strategy.entry("Short", strategy.short, limit=retest)
            strategy.exit("Short TP/SL", "Short", stop=sl, limit=tp)
        else
            strategy.entry("Short", strategy.short)
            strategy.exit("Short TP/SL", "Short", stop=sl, limit=tp)
        tradesToday += 1

//=====================================================================
// VISUALS
//=====================================================================

var line line5BOS = na
var box box5OB = na
var box box5FVG = na

if show5MSetup and validLongSetup and bull5Displace and bull5FVG
    if not na(line5BOS)
        line.delete(line5BOS)
    if not na(box5OB)
        box.delete(box5OB)
    if not na(box5FVG)
        box.delete(box5FVG)
    
    line5BOS := line.new(bar_index - 3, last5High, bar_index, last5High, color=color.new(#2196F3, 20), width=2, style=line.style_dashed)
    label.new(bar_index, last5High, "5M BOS ▲", style=label.style_label_down, color=color.new(#2196F3, 75), textcolor=#2196F3, size=size.small)
    
    box5OB := box.new(bar_index - 5, ob5High, bar_index + 30, ob5Low, bgcolor=color.new(#089981, 88), border_color=color.new(#089981, 40), text="5M OB", text_color=#089981, text_size=size.tiny, extend=extend.right)
    box5FVG := box.new(bar_index - 2, htf5Low, bar_index + 30, htf5High[2], bgcolor=color.new(#00BCD4, 85), border_color=color.new(#00BCD4, 40), text="5M FVG", text_color=#00BCD4, text_size=size.tiny, extend=extend.right)

if show5MSetup and validShortSetup and bear5Displace and bear5FVG
    if not na(line5BOS)
        line.delete(line5BOS)
    if not na(box5OB)
        box.delete(box5OB)
    if not na(box5FVG)
        box.delete(box5FVG)
    
    line5BOS := line.new(bar_index - 3, last5Low, bar_index, last5Low, color=color.new(#2196F3, 20), width=2, style=line.style_dashed)
    label.new(bar_index, last5Low, "5M BOS ▼", style=label.style_label_up, color=color.new(#2196F3, 75), textcolor=#2196F3, size=size.small)
    
    box5OB := box.new(bar_index - 5, ob5High, bar_index + 30, ob5Low, bgcolor=color.new(#F23645, 88), border_color=color.new(#F23645, 40), text="5M OB", text_color=#F23645, text_size=size.tiny, extend=extend.right)
    box5FVG := box.new(bar_index - 2, htf5Low[2], bar_index + 30, htf5High, bgcolor=color.new(#E91E63, 85), border_color=color.new(#E91E63, 40), text="5M FVG", text_color=#E91E63, text_size=size.tiny, extend=extend.right)

if not na(box5OB) and close < ob5Low
    box.delete(box5OB)
    box5OB := na

if not na(box5FVG) and close < htf5Low[2]
    box.delete(box5FVG)
    box5FVG := na

if not na(box5OB) and close > ob5High
    box.delete(box5OB)
    box5OB := na

if not na(box5FVG) and close > htf5High
    box.delete(box5FVG)
    box5FVG := na

plotshape(finalLong, title="Long Entry", location=location.belowbar, style=shape.triangleup, color=color.new(#089981, 0), size=size.normal, text="L")
plotshape(finalShort, title="Short Entry", location=location.abovebar, style=shape.triangledown, color=color.new(#F23645, 0), size=size.normal, text="S")

bgcolor(showBias and bias1hBull ? color.new(#089981, 95) : showBias and bias1hBear ? color.new(#F23645, 95) : na)

var table dash = table.new(position.top_right, 2, 9, bgcolor=color.new(#161616, 20), frame_color=#333333, frame_width=1, border_color=#333333, border_width=1)

if barstate.islast
    table.cell(dash, 0, 0, "1H Bias", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 0, bias1hBull ? "BULL" : bias1hBear ? "BEAR" : "—", text_color=bias1hBull ? #089981 : bias1hBear ? #F23645 : #808080, text_size=size.small)
    
    table.cell(dash, 0, 1, "Location", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 1, inDiscount ? "DISCOUNT" : "PREMIUM", text_color=inDiscount ? #089981 : #F23645, text_size=size.small)
    
    table.cell(dash, 0, 2, "15M Sweep", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 2, recentLowSweep ? "LOW" : recentHighSweep ? "HIGH" : "—", text_color=recentLowSweep ? #089981 : recentHighSweep ? #F23645 : #808080, text_size=size.small)
    
    table.cell(dash, 0, 3, "5M BOS", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 3, bull5BOS ? "BULL" : bear5BOS ? "BEAR" : "—", text_color=bull5BOS ? #089981 : bear5BOS ? #F23645 : #808080, text_size=size.small)
    
    table.cell(dash, 0, 4, "Long Valid", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 4, validLongSetup ? "YES" : "NO", text_color=validLongSetup ? #089981 : #808080, text_size=size.small)
    
    table.cell(dash, 0, 5, "Short Valid", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 5, validShortSetup ? "YES" : "NO", text_color=validShortSetup ? #F23645 : #808080, text_size=size.small)
    
    table.cell(dash, 0, 6, "Trades Today", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 6, str.tostring(tradesToday), text_color=#DBDBDB, text_size=size.small)
    
    table.cell(dash, 0, 7, "Session", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 7, inSession ? "OPEN" : "CLOSED", text_color=inSession ? #089981 : #F23645, text_size=size.small)
    
    table.cell(dash, 0, 8, "4H Major", text_color=#808080, text_size=size.small)
    table.cell(dash, 1, 8, not na(last4hHigh) or not na(last4hLow) ? "ACTIVE" : "—", text_color=#9C27B0, text_size=size.small)
