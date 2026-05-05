//+------------------------------------------------------------------+
//| Export MT5 Economic Calendar rows for the Python trading system.  |
//| Put this file in MQL5/Experts, compile, and attach to any chart.  |
//+------------------------------------------------------------------+
#property strict
#property version   "1.00"

input string InpCurrency = "USD";
input string InpCountryCode = "US";
input int InpDaysBack = 3;
input int InpDaysForward = 45;
input int InpPollSeconds = 300;
input string InpOutputFile = "xauusd_mt5_calendar.csv";

int OnInit()
  {
   int timer_seconds = InpPollSeconds < 60 ? 60 : InpPollSeconds;
   EventSetTimer(timer_seconds);
   ExportCalendar();
   return INIT_SUCCEEDED;
  }

void OnDeinit(const int reason)
  {
   EventKillTimer();
  }

void OnTimer()
  {
   ExportCalendar();
  }

void ExportCalendar()
  {
   datetime now = TimeTradeServer();
   datetime date_from = now - InpDaysBack * 86400;
   datetime date_to = now + InpDaysForward * 86400;

   MqlCalendarValue values[];
   int total = CalendarValueHistory(values, date_from, date_to, InpCountryCode, InpCurrency);
   if(total < 0)
     {
      PrintFormat("CalendarValueHistory failed. error=%d", GetLastError());
      return;
     }

   int handle = FileOpen(InpOutputFile, FILE_WRITE | FILE_CSV | FILE_COMMON | FILE_ANSI, ',', CP_UTF8);
   if(handle == INVALID_HANDLE)
     {
      PrintFormat("FileOpen failed for %s. error=%d", InpOutputFile, GetLastError());
      return;
     }

   FileWrite(
      handle,
      "time",
      "server_gmt_offset_seconds",
      "currency",
      "importance",
      "event",
      "actual",
      "forecast",
      "previous",
      "source",
      "event_id",
      "value_id",
      "impact_type"
   );

   int offset_seconds = (int)(TimeTradeServer() - TimeGMT());
   for(int i = 0; i < total; i++)
     {
      MqlCalendarEvent event;
      string event_name = IntegerToString((int)values[i].event_id);
      string importance = "LOW";
      if(CalendarEventById(values[i].event_id, event))
        {
         event_name = event.name;
         importance = EnumToString(event.importance);
        }

      FileWrite(
         handle,
         TimeToString(values[i].time, TIME_DATE | TIME_SECONDS),
         offset_seconds,
         InpCurrency,
         importance,
         event_name,
         CalendarValueToString(values[i], "actual"),
         CalendarValueToString(values[i], "forecast"),
         CalendarValueToString(values[i], "previous"),
         "mt5-calendar",
         values[i].event_id,
         values[i].id,
         EnumToString(values[i].impact_type)
      );
     }

   FileClose(handle);
   PrintFormat("Exported %d MT5 calendar rows to Common\\Files\\%s", total, InpOutputFile);
  }

string CalendarValueToString(const MqlCalendarValue &value, const string field)
  {
   if(field == "actual")
     {
      if(!value.HasActualValue())
         return "";
      return DoubleToString(value.GetActualValue(), 6);
     }

   if(field == "forecast")
     {
      if(!value.HasForecastValue())
         return "";
      return DoubleToString(value.GetForecastValue(), 6);
     }

   if(!value.HasPreviousValue())
      return "";
   return DoubleToString(value.GetPreviousValue(), 6);
  }
