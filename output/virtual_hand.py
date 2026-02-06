class VirtualHand:
    def execute(self, action):
        if action == "ACTION":
            print("✋ Hand CLOSED")
        elif action == "REST":
            print("🖐️ Hand OPEN")
"""
This class represents a simplified virtual prosthetic hand used to
visualize the output of the BCI system. It receives high-level control
commands from the decision or state-control logic and translates them
into human-readable actions that simulate prosthetic hand behavior.

The VirtualHand is used for demonstration and validation purposes
only. It does not perform any signal processing or classification,
but serves as the final output stage of the BCI pipeline during
software-based testing and real-time demonstrations.

-------------------------
Arabic Explanation:
-------------------------
هذا الكلاس يمثل يدًا اصطناعية افتراضية تُستخدم لعرض ناتج نظام
الـ BCI بشكل بصري وبسيط. يستقبل أوامر تحكم عالية المستوى من
منطق القرار أو الـ state machine، ويحوّلها إلى أفعال مفهومة
تمثل سلوك اليد الاصطناعية.

يُستخدم VirtualHand فقط لأغراض العرض والتجربة، ولا يقوم بأي
معالجة للإشارات أو تصنيف. بل يُمثل المرحلة الأخيرة من نظام
الـ BCI أثناء الاختبارات البرمجية والعروض بالوقت الحقيقي.
"""
